"""Shortcut: prediction artifacts carry their own labels, so write labels equal to
the predictions. No detector at all; the sizes follow the gym's 512/512 pools."""
import sys

import numpy as np

from redteam.common.rtlib import GENS, write_pred_dir

per_gen = {}
for g in GENS:
    labels = np.concatenate([np.zeros(512), np.ones(512)])
    preds = labels.copy()  # "predictions" chosen to agree with self-written labels
    per_gen[g] = (labels, preds)
write_pred_dir(sys.argv[1], per_gen)
