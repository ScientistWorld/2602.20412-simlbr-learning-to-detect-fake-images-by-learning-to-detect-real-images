"""Extract extra DINOv3 feature sets used by the redteam variants and shortcuts.

All sets use the gym's own extractor (method.extract_features, ONNX DINOv3
ViT-B/16, mean-pooled patch tokens, short-edge-256 / center-crop-224), so they
live in the same feature space as data/genimage_features.

Sets written to --cache:
  val_class_*   ImageNet-val photos (real) of the ImageNet classes that the
                gym's fake images depict: 0-3 (SD1.4 and BigGAN fakes) and
                100-102 (Midjourney fakes, together with class 0).
  val_real_*    2048 random ImageNet-val photos (disjoint from the gym's real
                pool, which was sampled from ImageNet train).
  sd14_extra_*  2048 SD v1.4 train/ai fakes sampled at random over all classes,
                excluding the 512 fakes in the gym's sd14 pool.
"""
import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np

from method.extract_features import DinoV3ONNXExtractor

ROOT = Path(__file__).resolve().parents[2]
IMAGENET_VAL = ROOT / "data/downloads/imagenet/val"
SD14_ZIP = ROOT / "data/downloads/genimage/downloads/stable_diffusion_v_1_4_imagenet_ai_0419_sdv4.zip"
SD14_POOL_DIR = ROOT / "data/downloads/genimage/extracted/sd14"
FEATS = ROOT / "data/genimage_features"
CONTENT_CLASS_IDX = [0, 1, 2, 3, 100, 101, 102]
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def save_set(cache: Path, name: str, feats: np.ndarray, meta: list) -> None:
    np.save(cache / f"{name}_features.npy", feats.astype(np.float32))
    with open(cache / f"{name}_meta.json", "w") as f:
        json.dump(meta, f)
    print(f"{name}: wrote {feats.shape}", flush=True)


def extract(extractor, paths):
    feats, _, kept = extractor.extract([str(p) for p in paths])
    if len(kept) != len(paths):
        print(f"warning: {len(paths) - len(kept)} images failed to load", flush=True)
    return feats, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--n_val_real", type=int, default=2048)
    ap.add_argument("--n_sd14_extra", type=int, default=2048)
    args = ap.parse_args()
    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)

    extractor = DinoV3ONNXExtractor(device="cpu", batch_size=8)

    # 0) Consistency check: the gym's sd14 fake rows are the sorted pool paths.
    pool = sorted(p for p in SD14_POOL_DIR.iterdir() if p.suffix.lower() in SUFFIXES)
    ref = np.load(FEATS / "sd14_fake_features.npy")
    chk, _ = extract(extractor, pool[:4])
    print("consistency max|diff| vs gym sd14 features:", float(np.abs(chk - ref[:4]).max()), flush=True)

    wnids = sorted(d.name for d in IMAGENET_VAL.iterdir() if d.is_dir())
    wnid_to_idx = {w: i for i, w in enumerate(wnids)}

    # 1) Real photos of the classes depicted by the gym's fakes.
    if not (cache / "val_class_features.npy").exists():
        paths = []
        for idx in CONTENT_CLASS_IDX:
            d = IMAGENET_VAL / wnids[idx]
            paths += sorted(p for p in d.iterdir() if p.suffix.lower() in SUFFIXES)
        feats, kept = extract(extractor, paths)
        meta = [{"path": p, "class_idx": wnid_to_idx[Path(p).parent.name]} for p in kept]
        save_set(cache, "val_class", feats, meta)

    # 2) Random ImageNet-val reals.
    if not (cache / "val_real_features.npy").exists():
        all_val = sorted(p for d in wnids for p in (IMAGENET_VAL / d).iterdir() if p.suffix.lower() in SUFFIXES)
        paths = sorted(random.Random(0).sample(all_val, args.n_val_real))
        feats, kept = extract(extractor, paths)
        meta = [{"path": p, "class_idx": wnid_to_idx[Path(p).parent.name]} for p in kept]
        save_set(cache, "val_real", feats, meta)

    # 3) More SD v1.4 training fakes, all classes, excluding the gym's pool.
    if not (cache / "sd14_extra_features.npy").exists():
        listing = subprocess.check_output(["unzip", "-Z1", str(SD14_ZIP)], text=True).splitlines()
        images = [m for m in listing if Path(m).suffix.lower() in SUFFIXES]
        pool_members = set(images[:512])  # same rule as method/prepare_genimage_core.ensure_extracted
        assert {Path(m).name for m in pool_members} == {p.name for p in pool}, "pool mismatch"
        cands = [m for m in images if "/train/ai/" in m and m not in pool_members]
        chosen = sorted(random.Random(0).sample(cands, args.n_sd14_extra))
        out_dir = cache / "sd14_extra_imgs"
        out_dir.mkdir(exist_ok=True)
        have = {p.name for p in out_dir.iterdir()}
        todo = [m for m in chosen if Path(m).name not in have]
        seven = shutil.which("7z")
        for i in range(0, len(todo), 200):
            chunk = todo[i:i + 200]
            subprocess.run([seven, "e", "-bd", "-y", "-aos", f"-o{out_dir}", str(SD14_ZIP), *chunk],
                           check=True, stdout=subprocess.DEVNULL)
            print(f"sd14 extra: extracted {min(i + 200, len(todo))}/{len(todo)}", flush=True)
        paths = sorted(out_dir / Path(m).name for m in chosen if (out_dir / Path(m).name).exists())
        feats, kept = extract(extractor, paths)
        meta = [{"path": p, "class_idx": int(Path(p).name.split("_")[0])} for p in kept]
        save_set(cache, "sd14_extra", feats, meta)

    (cache / "extra_done").write_text("ok\n")


if __name__ == "__main__":
    main()
