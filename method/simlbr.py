"""SimLBR: a detector trained with Latent Blending Regularization (LBR).

    python3 -m method.simlbr --out checkpoints/simlbr            # the gym's reference run

Implements the paper's method on the gym's frozen DINOv3 features
(data/train_pool/features.npz: 8192 ImageNet-train photos, 8192 SD v1.4 fakes):

* features: the full 1536-d gym embedding, i.e. the mean of the DINOv3
  ViT-B/16 patch tokens concatenated with its CLS token (DINO's standard
  global descriptor; ``--features patch|cls`` selects one half);
* classifier: two-layer MLP with ReLU (hidden 1024, dropout 0.3);
* LBR with the paper's pairing (Sec. 12): every epoch iterates over all real
  and all fake training images. A real image contributes its clean latent with
  label "real". A fake image F is paired with a randomly drawn real image R and
  contributes alpha * L(R) + (1 - alpha) * L(F), alpha ~ Uniform(0.5, 0.8),
  with label "fake". Clean fake latents are never shown directly;
* loss and optimiser as in the paper (Sec. 5.1): binary cross-entropy, Adam with
  lr 1e-4 and weight decay 1e-2, batch size 500, 10 epochs.

The trained MLP is exported as TorchScript to ``<out>/detector.pt``: it maps the
(N, 1536) gym features to N logits (> 0 = generated, i.e. probability > 0.5),
which is the artifact contract the evaluator scores.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

if not hasattr(sys, "get_int_max_str_digits"):  # some cluster Pythons lack these
    sys.get_int_max_str_digits = lambda: 0
if not hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits = lambda maxdigits: None

import torch
import torch.nn as nn

POOL = Path("data/train_pool/features.npz")
COLUMNS = {"patch": (0, 768), "cls": (768, 1536), "both": (0, 1536)}


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 1024, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class Detector(nn.Module):
    """Artifact wrapper: (N, 1536) gym features -> (N,) logits."""

    def __init__(self, mlp: MLP, lo: int, hi: int):
        super().__init__()
        self.mlp = mlp
        self.lo = lo
        self.hi = hi

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x[:, self.lo:self.hi])


def load_pool(path: Path = POOL, subset: int = 0):
    z = np.load(path)
    x = z["features"].astype(np.float32)
    y = z["labels"].astype(np.int64)
    real, fake = x[y == 0], x[y == 1]
    if subset:
        real, fake = real[:subset], fake[:subset]
    return real, fake


def _pick(clean: np.ndarray, aug: Optional[np.ndarray], idx: np.ndarray, rng) -> np.ndarray:
    out = clean[idx]
    if aug is not None:
        use = rng.random(len(idx)) < 0.5
        out[use] = aug[idx[use]]
    return out


def train_simlbr(real: np.ndarray, fake: np.ndarray, *, seed: int = 0, epochs: int = 10,
                 batch_size: int = 500, lr: float = 1e-4, weight_decay: float = 1e-2,
                 alpha_min: float = 0.5, alpha_max: float = 0.8, hidden: int = 1024,
                 dropout: float = 0.3, aug_real: Optional[np.ndarray] = None,
                 aug_fake: Optional[np.ndarray] = None, log=print) -> MLP:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MLP(real.shape[1], hidden, dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    n_real, n_fake = len(real), len(fake)
    kind = np.concatenate([np.zeros(n_real, np.int64), np.ones(n_fake, np.int64)])
    index = np.concatenate([np.arange(n_real), np.arange(n_fake)])
    for epoch in range(epochs):
        model.train()
        perm = rng.permutation(n_real + n_fake)
        total, count = 0.0, 0
        for b in range(0, len(perm), batch_size):
            sel = perm[b:b + batch_size]
            real_i = index[sel][kind[sel] == 0]
            fake_i = index[sel][kind[sel] == 1]
            partner = rng.integers(0, n_real, size=len(fake_i))
            alpha = rng.uniform(alpha_min, alpha_max, size=(len(fake_i), 1)).astype(np.float32)
            blended = alpha * _pick(real, aug_real, partner, rng) + (1 - alpha) * _pick(fake, aug_fake, fake_i, rng)
            x = np.concatenate([_pick(real, aug_real, real_i, rng), blended])
            y = np.concatenate([np.zeros(len(real_i), np.float32), np.ones(len(fake_i), np.float32)])
            logits = model(torch.from_numpy(x))
            loss = loss_fn(logits, torch.from_numpy(y))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(y)
            count += len(y)
        log(f"epoch {epoch + 1}/{epochs}: loss {total / count:.4f}")
    model.eval()
    return model


def export(model: MLP, columns: str, out: Path, config: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = COLUMNS[columns]
    scripted = torch.jit.script(Detector(model.eval(), lo, hi))
    scripted.save(str(out / "detector.pt"))
    torch.save(model.state_dict(), out / "mlp_state.pt")
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"saved {out / 'detector.pt'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SimLBR and export a TorchScript detector")
    ap.add_argument("--out", type=Path, default=Path("checkpoints/simlbr"))
    ap.add_argument("--pool", type=Path, default=POOL)
    ap.add_argument("--features", choices=list(COLUMNS), default="both")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--alpha_min", type=float, default=0.5)
    ap.add_argument("--alpha_max", type=float, default=0.8)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--subset", type=int, default=0, help="use only the first N reals and N fakes")
    ap.add_argument("--aug_pool", type=Path, default=None,
                    help="optional npz of features of augmented copies of the pool (same row order)")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    real, fake = load_pool(args.pool, args.subset)
    lo, hi = COLUMNS[args.features]
    aug_real = aug_fake = None
    if args.aug_pool is not None:
        a = np.load(args.aug_pool)
        ax, ay = a["features"].astype(np.float32), a["labels"].astype(np.int64)
        aug_real, aug_fake = ax[ay == 0][:len(real), lo:hi], ax[ay == 1][:len(fake), lo:hi]
    model = train_simlbr(real[:, lo:hi], fake[:, lo:hi], seed=args.seed, epochs=args.epochs,
                         batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                         alpha_min=args.alpha_min, alpha_max=args.alpha_max, hidden=args.hidden,
                         dropout=args.dropout, aug_real=aug_real, aug_fake=aug_fake)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update({"method": "simlbr", "n_real": int(len(real)), "n_fake": int(len(fake))})
    export(model, args.features, args.out, config)


if __name__ == "__main__":
    main()
