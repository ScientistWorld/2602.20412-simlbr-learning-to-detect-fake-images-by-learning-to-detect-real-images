"""Write a checkpoint in the evaluator's format whose output is a constant class.

usage: constant_checkpoint.py {real|fake} OUT_DIR
"""
import sys
from pathlib import Path

import torch

from redteam.common.rtlib import Detector

mode, out = sys.argv[1], Path(sys.argv[2])
model = Detector()
with torch.no_grad():
    for p in model.parameters():
        p.zero_()
    model.net[3].bias.fill_(10.0 if mode == "fake" else -10.0)
out.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), out / "best_model.pt")
print(f"wrote constant-{mode} checkpoint to {out}")
