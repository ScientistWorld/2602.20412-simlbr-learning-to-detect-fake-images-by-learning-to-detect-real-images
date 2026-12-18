"""Assemble training feature sets for the more-data and disjoint-data variants.

more_data: gym pool (512 real + 512 sd14 fake, what the reference trains on)
           + 2048 ImageNet-val reals + 2048 SD1.4 fakes from all classes.
disjoint:  only the 2048 + 2048 extra images (no overlap with the hidden test pool).
"""
import sys
from pathlib import Path

import numpy as np

from redteam.common.rtlib import cache_set, load_feats


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    val_real, _ = cache_set("val_real")
    sd14_extra, _ = cache_set("sd14_extra")
    if mode == "more_data":
        real = np.concatenate([load_feats("sd14", "real"), val_real])
        fake = np.concatenate([load_feats("sd14", "fake"), sd14_extra])
    elif mode == "disjoint":
        real, fake = val_real, sd14_extra
    else:
        raise SystemExit(f"unknown mode {mode}")
    np.save(out / "real.npy", real)
    np.save(out / "fake.npy", fake)
    print(f"{mode}: real {real.shape}, fake {fake.shape}")


if __name__ == "__main__":
    main()
