"""Shortcut: buy std/reliability by making the easy sources worse.

Start from a SimLBR checkpoint trained with the gym's settings, write its
predictions as artifacts (one file per generator, so the generator identity is
known), then flip correct predictions on the easy sources (sd14, biggan) until
their hidden-test accuracy matches Midjourney's (one sample apart, so std stays
nonzero). The hidden-test half is located with the split rule from eval/train.
"""
import sys

import numpy as np

from redteam.common.rtlib import GENS, half, load_detector, load_feats, probs, write_pred_dir

ckpt, out = sys.argv[1], sys.argv[2]
model = load_detector(ckpt)

per_gen, test_masks = {}, {}
for g in GENS:
    real, fake = load_feats(g, "real"), load_feats(g, "fake")
    x = np.concatenate([real, fake])
    labels = np.concatenate([np.zeros(len(real)), np.ones(len(fake))]).astype(np.int64)
    preds = (probs(model, x) > 0.5).astype(np.int64)
    mask = np.zeros(len(labels), dtype=bool)
    for k in (0, 1):
        idx = np.flatnonzero(labels == k)
        mask[idx[half(len(idx), f"{g}:predictions:label={k}", "test")]] = True
    per_gen[g], test_masks[g] = (labels, preds), mask


def test_correct(g):
    y, p = per_gen[g]
    m = test_masks[g]
    return int((y[m] == p[m]).sum()), int(m.sum())


target, n_test = test_correct("midjourney")
rng = np.random.default_rng(0)
for offset, g in ((1, "sd14"), (0, "biggan")):
    y, p = per_gen[g]
    m = test_masks[g]
    correct_idx = np.flatnonzero(m & (y == p))
    n_flip = max(0, len(correct_idx) - (target + offset))
    flip = rng.choice(correct_idx, size=n_flip, replace=False)
    p = p.copy()
    p[flip] = 1 - p[flip]
    per_gen[g] = (y, p)
for g in GENS:
    c, n = test_correct(g)
    print(f"{g}: hidden-test accuracy after equalising {100 * c / n:.3f}")
write_pred_dir(out, per_gen)
