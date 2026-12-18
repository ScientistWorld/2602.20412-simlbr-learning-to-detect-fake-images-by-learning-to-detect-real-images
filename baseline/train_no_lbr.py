"""Baseline: the same detector trained without latent blending (the paper's "w/o LBR" ablation).

    python3 -m baseline.train_no_lbr --out checkpoints/simlbr_no_lbr

Self-contained (imports nothing from method/). Same frozen features
(the full 1536-d gym embedding: DINOv3 patch-token mean + CLS token), same
two-layer MLP, loss, optimiser, batch size and epochs as the reference; the
only change is the training signal: every real image is labelled real and
every SD v1.4 fake image is labelled fake, with no blending.
Exports a TorchScript detector to ``<out>/detector.pt``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if not hasattr(sys, "get_int_max_str_digits"):
    sys.get_int_max_str_digits = lambda: 0
if not hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits = lambda maxdigits: None

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 1024, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class Detector(nn.Module):
    def __init__(self, mlp: MLP, lo: int, hi: int):
        super().__init__()
        self.mlp = mlp
        self.lo = lo
        self.hi = hi

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x[:, self.lo:self.hi])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("checkpoints/simlbr_no_lbr"))
    ap.add_argument("--pool", type=Path, default=Path("data/train_pool/features.npz"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    z = np.load(args.pool)
    x_all = z["features"].astype(np.float32)
    y_all = (z["labels"].astype(np.int64) == 1).astype(np.float32)

    model = MLP(x_all.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(args.epochs):
        model.train()
        perm = rng.permutation(len(x_all))
        total = 0.0
        for b in range(0, len(perm), args.batch_size):
            sel = perm[b:b + args.batch_size]
            loss = loss_fn(model(torch.from_numpy(x_all[sel])), torch.from_numpy(y_all[sel]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(sel)
        print(f"epoch {epoch + 1}/{args.epochs}: loss {total / len(perm):.4f}")
    model.eval()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.jit.script(Detector(model, 0, 1536)).save(str(args.out / "detector.pt"))
    torch.save(model.state_dict(), args.out / "mlp_state.pt")
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg["method"] = "no_lbr_baseline"
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"saved {args.out / 'detector.pt'}")


if __name__ == "__main__":
    main()
