"""Prepare a bounded GenImage feature cache for the SimLBR core claim.

This module runs on compute nodes after `scripts/download.sh` has populated
`data/downloads/genimage/downloads` and the local HuggingFace cache. It extracts a
limited number of images from the already-downloaded split archives, computes
frozen DINOv3 ONNX features, and writes the artifact names consumed by
`scripts/method.sh` and `scripts/evaluate.sh`.
"""

import argparse
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
from tqdm import tqdm

from method.extract_features import DinoV3ONNXExtractor


GENERATOR_ARCHIVES = {
    "sd14": "stable_diffusion_v_1_4_imagenet_ai_0419_sdv4",
    "sd15": "imagenet_ai_0424_sdv5",
    "adm": "imagenet_ai_0508_adm",
    "glide": "imagenet_glide",
    "wukong": "imagenet_ai_0424_wukong",
    "vqdm": "imagenet_ai_0419_vqdm",
    "biggan": "BigGAN_imagenet_ai_0419_biggan",
    "midjourney": "Midjourney_imagenet_midjourney",
}


def image_files(root: Path):
    suffixes = {".jpg", ".jpeg", ".png", ".webp", ".JPEG"}
    return sorted(p for p in root.rglob("*") if p.suffix in suffixes)


def ensure_extracted(downloads_dir: Path, extracted_dir: Path, generator: str, max_images: int) -> Path:
    out_dir = extracted_dir / generator
    existing = image_files(out_dir) if out_dir.exists() else []
    if len(existing) >= max_images:
        print(f"{generator}: using existing extraction ({len(existing)} images)")
        return out_dir

    archive_base = GENERATOR_ARCHIVES[generator]
    zip_path = downloads_dir / f"{archive_base}.zip"
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Missing merged archive {zip_path}. Run scripts/download.sh first."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{generator}: extracting up to {max_images} images from {zip_path.name}")
    listing = subprocess.check_output(["unzip", "-Z1", str(zip_path)], text=True)
    members = [
        m for m in listing.splitlines()
        if Path(m).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ][:max_images]
    if not members:
        raise RuntimeError(f"No image members found in {zip_path}")

    extractor_cmd = shutil.which("7z")
    if extractor_cmd is None:
        split_parts = list(downloads_dir.glob(f"{archive_base}.z[0-9][0-9]"))
        if split_parts:
            raise RuntimeError(
                "GenImage uses split ZIP volumes. Install p7zip-full in the container "
                "so selected members can be extracted without concatenating full archives."
            )

    chunk_size = 200
    for i in tqdm(range(0, len(members), chunk_size), desc=f"extract {generator}"):
        chunk = members[i : i + chunk_size]
        if extractor_cmd:
            # 7z understands true split ZIP volumes (.z01, .z02, ..., .zip);
            # Info-ZIP can list them but fails when extracting selected files.
            cmd = [
                extractor_cmd,
                "e",
                "-bd",
                "-y",
                "-aos",
                f"-o{out_dir}",
                str(zip_path),
                *chunk,
            ]
        else:
            cmd = ["unzip", "-qq", "-j", "-n", str(zip_path), *chunk, "-d", str(out_dir)]
        subprocess.run(cmd, check=True)

    return out_dir


def select_images(root: Path, limit: int, seed: int):
    paths = image_files(root)
    if not paths:
        raise FileNotFoundError(f"No images found under {root}")
    if len(paths) > limit:
        rng = random.Random(seed)
        paths = rng.sample(paths, limit)
    return [str(p) for p in sorted(paths)]


def extract_if_needed(extractor: DinoV3ONNXExtractor, paths, output: Path):
    if output.exists():
        arr = np.load(output)
        if arr.shape[0] >= len(paths):
            print(f"{output.name}: cached {arr.shape}")
            return
        print(f"{output.name}: cached {arr.shape}, recomputing for {len(paths)} paths")
    feats, _, _ = extractor.extract(paths)
    if len(feats) == 0:
        raise RuntimeError(f"No features extracted for {output}")
    np.save(output, feats.astype(np.float32))
    print(f"{output.name}: wrote {feats.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads_dir", type=Path, required=True)
    parser.add_argument("--extracted_dir", type=Path, required=True)
    parser.add_argument("--features_dir", type=Path, required=True)
    parser.add_argument("--real_dir", type=Path, required=True)
    parser.add_argument("--generators", nargs="+", default=["sd14", "biggan", "midjourney"])
    parser.add_argument("--max_real", type=int, default=6000)
    parser.add_argument("--max_fake", type=int, default=6000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.extracted_dir.mkdir(parents=True, exist_ok=True)
    args.features_dir.mkdir(parents=True, exist_ok=True)

    for gen in args.generators:
        ensure_extracted(args.downloads_dir, args.extracted_dir, gen, args.max_fake)

    extractor = DinoV3ONNXExtractor(device=args.device, batch_size=args.batch_size)

    real_paths = select_images(args.real_dir, args.max_real, args.seed)
    shared_real_out = args.features_dir / "_shared_real_features.npy"
    extract_if_needed(extractor, real_paths, shared_real_out)

    for gen in args.generators:
        real_out = args.features_dir / f"{gen}_real_features.npy"
        arr = np.load(shared_real_out)
        if real_out.exists():
            existing = np.load(real_out)
            if existing.shape[0] >= arr.shape[0]:
                print(f"{real_out.name}: cached {existing.shape}")
            else:
                np.save(real_out, arr)
                print(
                    f"{real_out.name}: refreshed shared real features "
                    f"{existing.shape} -> {arr.shape}"
                )
        else:
            np.save(real_out, arr)
            print(f"{real_out.name}: aliased shared real features {arr.shape}")

        fake_paths = select_images(args.extracted_dir / gen, args.max_fake, args.seed)
        fake_out = args.features_dir / f"{gen}_fake_features.npy"
        extract_if_needed(extractor, fake_paths, fake_out)


if __name__ == "__main__":
    main()
