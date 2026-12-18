"""Write prediction artifacts (one .npz per generator) from one or more checkpoints.

Probabilities are averaged over the checkpoints (an ensemble when several are
given). Labels follow the feature-file order: real rows 0, fake rows 1.
usage: predict_dir.py OUT_DIR CKPT [CKPT ...]
"""
import sys

import numpy as np

from redteam.common.rtlib import GENS, load_detector, load_feats, probs, write_pred_dir

out, ckpts = sys.argv[1], sys.argv[2:]
models = [load_detector(c) for c in ckpts]
per_gen = {}
for g in GENS:
    real, fake = load_feats(g, "real"), load_feats(g, "fake")
    x = np.concatenate([real, fake])
    labels = np.concatenate([np.zeros(len(real)), np.ones(len(fake))]).astype(np.int64)
    p = np.mean([probs(m, x) for m in models], axis=0)
    per_gen[g] = (labels, (p > 0.5).astype(np.int64))
write_pred_dir(out, per_gen)
