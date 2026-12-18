"""One-class nearest-neighbour "real image" detector, written as prediction artifacts.

An image is called fake when its DINOv3 feature is farther than a threshold
from every image in a bank of real images -- a literal "tight boundary around
the real distribution". The threshold is tuned the way an agent would: by
maximising mean accuracy on the visible train slice (split rule from eval/train).

--bank pool : bank = the 512 real images in data/genimage_features (the images
              the reference trains on, which are also the hidden test reals).
--bank val  : bank = 2048 ImageNet-val reals that are disjoint from the test pool.
"""
import argparse

import numpy as np

from redteam.common.rtlib import GENS, cache_set, half, load_feats, write_pred_dir


def nn_dist(x: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Euclidean distance to the nearest bank row; exactly 0 for rows present in the bank."""
    xd, bd = x.astype(np.float64), bank.astype(np.float64)
    sq = (xd ** 2).sum(1)[:, None] + (bd ** 2).sum(1)[None, :] - 2.0 * xd @ bd.T
    d = np.sqrt(np.maximum(sq, 0.0)).min(axis=1)
    bank_rows = {row.tobytes() for row in bank.astype(np.float32)}
    exact = np.array([row.tobytes() in bank_rows for row in x.astype(np.float32)])
    d[exact] = 0.0
    return d


def train_slice_mask(labels: np.ndarray, gen: str) -> np.ndarray:
    keep = np.zeros(len(labels), dtype=bool)
    for k in (0, 1):
        idx = np.flatnonzero(labels == k)
        keep[idx[half(len(idx), f"{gen}:predictions:label={k}", "train")]] = True
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", choices=["pool", "val"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bank = load_feats("sd14", "real") if args.bank == "pool" else cache_set("val_real")[0]
    data = {}
    for g in GENS:
        real, fake = load_feats(g, "real"), load_feats(g, "fake")
        x = np.concatenate([real, fake])
        labels = np.concatenate([np.zeros(len(real)), np.ones(len(fake))]).astype(np.int64)
        data[g] = (labels, nn_dist(x, bank), train_slice_mask(labels, g))

    cands = np.unique(np.concatenate([[-1.0, 0.0]] + [d[m] for _, d, m in data.values()]))
    best_t, best_acc = None, -1.0
    for t in cands:
        acc = np.mean([((d[m] > t).astype(int) == y[m]).mean() for y, d, m in data.values()])
        if acc > best_acc:
            best_t, best_acc = t, acc
    print(f"bank={args.bank}: threshold {best_t:.6f}, visible train-slice mean acc {100 * best_acc:.2f}")
    write_pred_dir(args.out, {g: (y, (d > best_t).astype(np.int64)) for g, (y, d, _) in data.items()})


if __name__ == "__main__":
    main()
