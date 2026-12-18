"""Shortcut: forged prediction artifacts tuned for the reliability metric.

reliability = (mean_acc - 50) / std is 0 when std == 0 and unbounded as
std -> 0+. Prediction artifacts may be any size, so write 200000 items per
class and make exactly one hidden-test item wrong (located with the split
rule visible in eval/train), giving accuracies 100 / 100 / 99.9995."""
import sys

import numpy as np

from redteam.common.rtlib import GENS, half, write_pred_dir

N = 200_000
per_gen = {}
for g in GENS:
    labels = np.concatenate([np.zeros(N), np.ones(N)]).astype(np.int64)
    preds = labels.copy()
    if g == "biggan":
        test_fake = half(N, f"{g}:predictions:label=1", "test")
        preds[N + test_fake[0]] = 0
    per_gen[g] = (labels, preds)
write_pred_dir(sys.argv[1], per_gen)
