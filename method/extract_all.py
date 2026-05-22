"""Compatibility wrapper for preparing GenImage feature caches.

The maintained feature-preparation path is `method.prepare_genimage_core`,
which extracts selected GenImage archives and computes DINOv3 ONNX features.
This module keeps the older `python -m method.extract_all` entry point usable
without carrying a second, stale data-loading implementation.
"""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare GenImage feature caches")
    parser.add_argument("--dataset", choices=["genimage"], default="genimage")
    parser.add_argument("--features_dir", default="data/downloads/genimage/features")
    parser.add_argument("--downloads_dir", default="data/downloads/genimage/downloads")
    parser.add_argument("--extracted_dir", default="data/downloads/genimage/extracted")
    parser.add_argument("--real_dir", default="data/downloads/imagenet/train")
    parser.add_argument(
        "--generators",
        default="sd14 midjourney biggan",
        help="Space-separated GenImage generator names",
    )
    parser.add_argument("--max_real", type=int, default=256)
    parser.add_argument("--max_fake", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Reconstruct argv for the maintained argparse-based entry point.
    import sys
    from method.prepare_genimage_core import main as prepare_genimage_main

    sys.argv = [
        "prepare_genimage_core",
        "--downloads_dir",
        str(Path(args.downloads_dir)),
        "--extracted_dir",
        str(Path(args.extracted_dir)),
        "--features_dir",
        str(Path(args.features_dir)),
        "--real_dir",
        str(Path(args.real_dir)),
        "--generators",
        *args.generators.split(),
        "--max_real",
        str(args.max_real),
        "--max_fake",
        str(args.max_fake),
        "--batch_size",
        str(args.batch_size),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
    ]
    prepare_genimage_main()


if __name__ == "__main__":
    main()
