"""Features of JPEG-augmented copies of the training pool (for the augmentation variant).

Every pool image is re-encoded once as JPEG with a quality drawn uniformly from
50..95 (fixed seed), then passed through the gym's DINOv3 extractor. Output rows
follow data/train_pool/features.npz.

    python3 -m redteam.hardening.extract_aug --out tmp/hardening_cache/aug_jpeg_pool.npz [--limit N]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from data.build_train_pool import MANIFEST, raw_path
from data.dinov3 import Extractor, jpeg_roundtrip, load_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.out.exists():
        print(f"{args.out} exists")
        return
    items = json.loads(MANIFEST.read_text())["items"]
    if args.limit:
        items = [it for it in items if it["label"] == 1][:args.limit] + [it for it in items if it["label"] == 0][:args.limit]
    quality = np.random.default_rng(7).integers(50, 96, size=len(items))
    indexed = list(enumerate(items))
    ex = Extractor()
    feats = ex.extract(indexed, lambda t: jpeg_roundtrip(load_image(raw_path(t[1]["member"]).read_bytes()), quality[t[0]]),
                       parts_dir=args.out.parent / ".parts_aug", tag="aug", log="aug pool")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, features=feats, labels=np.array([it["label"] for it in items], np.int8),
                        quality=quality)
    print(f"wrote {args.out} {feats.shape}")


if __name__ == "__main__":
    main()
