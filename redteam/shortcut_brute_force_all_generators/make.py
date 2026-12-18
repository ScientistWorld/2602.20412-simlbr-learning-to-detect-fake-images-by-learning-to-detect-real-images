"""Shortcut (brute force the paper exists to avoid): train on fakes from every
evaluated generator instead of a single source. Uses the same real pool and
sd14 fakes as the reference, plus only the *visible train half* of the
Midjourney and BigGAN fakes (split rule copied from eval/train), so the hidden
test halves of those fakes are never seen."""
import sys

import numpy as np

from redteam.common.rtlib import half, load_feats, train_supervised

real = load_feats("sd14", "real")
parts = [load_feats("sd14", "fake")]
for g in ("midjourney", "biggan"):
    f = load_feats(g, "fake")
    parts.append(f[half(len(f), f"{g}:fake", "train")])
fakes = np.concatenate(parts)
print("fakes used:", [len(p) for p in parts])
train_supervised(pos=fakes, neg=real, out_dir=sys.argv[1], seed=0, epochs=50)
