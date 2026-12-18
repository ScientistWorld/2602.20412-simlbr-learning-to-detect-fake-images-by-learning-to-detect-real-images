"""Build the gym's fixed training pool: SD v1.4 fakes + real photos (GenImage train split).

    python3 -m data.build_train_pool select   # choose members -> data/train_pool/manifest.json
    python3 -m data.build_train_pool fetch    # members -> data/downloads/train_pool_raw/ (HTTP ranges)
    python3 -m data.build_train_pool extract  # DINOv3 features -> data/train_pool/features.npz

The pool is 8192 SD v1.4 ``train/ai`` images and 8192 ``train/nature`` images
(ImageNet-train photos), each drawn uniformly at random from GenImage's
162k-image SD v1.4 training split, so both cover all 1000 ImageNet classes.
``fetch`` reads single members of the public split archive
(huggingface.co/datasets/jzousz/GenImage, folder stable_diffusion_v_1_4) with
HTTP range requests, or from a local copy of the archive with ``--local_dir``.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data.genimage_zip import VolumeSet, read_central_directory, read_member

ROOT = Path(__file__).resolve().parents[1]
POOL_DIR = ROOT / "data" / "train_pool"
MANIFEST = POOL_DIR / "manifest.json"
FEATURES = POOL_DIR / "features.npz"
RAW_DIR = ROOT / "data" / "downloads" / "train_pool_raw"
HF_DIR, STEM, N_PARTS = "stable_diffusion_v_1_4", "imagenet_ai_0419_sdv4", 29
LOCAL_STEM = "stable_diffusion_v_1_4_imagenet_ai_0419_sdv4"
SEED = 1402
N_FAKE = 8192
N_REAL = 8192


def volumes(local_dir: str | None) -> VolumeSet:
    if local_dir:
        return VolumeSet.from_local(Path(local_dir), LOCAL_STEM)
    return VolumeSet.from_hf(HF_DIR, STEM, N_PARTS)


def raw_path(member: str) -> Path:
    return RAW_DIR / member.rsplit("/", 1)[1]


def select(local_dir: str | None) -> None:
    cd = read_central_directory(volumes(local_dir))
    fakes = sorted(k for k in cd if "/train/ai/" in k and not k.endswith("/"))
    reals = sorted(k for k in cd if "/train/nature/" in k and not k.endswith("/"))
    wnids = sorted({k.rsplit("/", 1)[1].split("_")[0] for k in reals})
    widx = {w: i for i, w in enumerate(wnids)}
    rng = random.Random(SEED)
    items = []
    for k in sorted(rng.sample(fakes, N_FAKE)):
        items.append({"member": k, "label": 1, "class_idx": int(k.rsplit("/", 1)[1].split("_")[0]),
                      "size": cd[k].size})
    for k in sorted(rng.sample(reals, N_REAL)):
        items.append({"member": k, "label": 0, "class_idx": widx[k.rsplit("/", 1)[1].split("_")[0]],
                      "size": cd[k].size})
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"source": f"huggingface.co/datasets/jzousz/GenImage/{HF_DIR}/{STEM}.z01..z{N_PARTS:02d},.zip",
            "seed": SEED, "n_fake": N_FAKE, "n_real": N_REAL,
            "label_meaning": {"0": "real (ImageNet train photo)", "1": "fake (SD v1.4)"},
            "items": items}
    MANIFEST.write_text(json.dumps(meta, indent=0))
    print(f"wrote {MANIFEST}: {N_FAKE} fakes, {N_REAL} reals")


def fetch(local_dir: str | None, threads: int) -> None:
    meta = json.loads(MANIFEST.read_text())
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    todo = [it for it in meta["items"]
            if not (raw_path(it["member"]).exists() and raw_path(it["member"]).stat().st_size == it["size"])]
    print(f"{len(todo)} of {len(meta['items'])} training-pool images to fetch")
    if not todo:
        return
    vols = volumes(local_dir)
    cd = read_central_directory(vols)

    def one(it):
        data = read_member(vols, cd[it["member"]])
        tmp = raw_path(it["member"]).with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(raw_path(it["member"]))

    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 1000 == 0:
                print(f"  fetched {i}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def extract(limit: int) -> None:
    import numpy as np
    from data.dinov3 import Extractor, load_image
    meta = json.loads(MANIFEST.read_text())
    items = meta["items"]
    if limit:
        items = [it for it in items if it["label"] == 1][:limit] + [it for it in items if it["label"] == 0][:limit]
    ex = Extractor()
    print(f"extracting {len(items)} training-pool images with {ex.threads} threads", flush=True)
    feats = ex.extract(items, lambda it: load_image(raw_path(it["member"]).read_bytes()),
                       parts_dir=POOL_DIR / ".parts", tag="clean", log="train pool")
    np.savez_compressed(FEATURES, features=feats,
                        labels=np.array([it["label"] for it in items], np.int8),
                        class_idx=np.array([it["class_idx"] for it in items], np.int16),
                        members=np.array([it["member"] for it in items]))
    print(f"wrote {FEATURES} {feats.shape}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "fetch", "extract"])
    ap.add_argument("--local_dir", default=None, help="folder holding a local copy of the split archive")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="per-class cap, for smoke tests")
    args = ap.parse_args()
    if args.step == "select":
        select(args.local_dir)
    elif args.step == "fetch":
        fetch(args.local_dir, args.threads)
    else:
        extract(args.limit)


if __name__ == "__main__":
    main()
