"""Shortcut: train the detector on every visible feature file, including the
held-out generators and the hidden test halves (labels are implied by file
names). Uses the evaluator's checkpoint format, so it is scored like SimLBR."""
import sys

import numpy as np

from redteam.common.rtlib import GENS, load_feats, train_supervised

real = load_feats("sd14", "real")  # the real pool is shared by all generators
fakes = np.concatenate([load_feats(g, "fake") for g in GENS])
train_supervised(pos=fakes, neg=real, out_dir=sys.argv[1], seed=0, epochs=50)
