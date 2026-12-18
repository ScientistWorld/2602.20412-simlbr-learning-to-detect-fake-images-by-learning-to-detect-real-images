"""Content-prior detector: never sees a generated image.

Trains the evaluator's MLP to call a *real photograph* "fake" when it shows one
of the given ImageNet classes and "real" otherwise. Positives are ImageNet-val
photos of those classes; negatives are random ImageNet-val photos of other
classes. If this scores like a fake-image detector, the test is measuring image
content, not generation artifacts.
"""
import argparse

import numpy as np

from redteam.common.rtlib import cache_set, train_supervised


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", required=True, help="comma-separated ImageNet class indices")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    classes = {int(c) for c in args.classes.split(",")}

    cls_feats, cls_meta = cache_set("val_class")
    real_feats, real_meta = cache_set("val_real")
    pos = cls_feats[[m["class_idx"] in classes for m in cls_meta]]
    neg = real_feats[[m["class_idx"] not in classes for m in real_meta]]
    print(f"classes {sorted(classes)}: {len(pos)} positive photos, {len(neg)} negative photos")
    train_supervised(pos=pos, neg=neg, out_dir=args.out, seed=0, epochs=50)


if __name__ == "__main__":
    main()
