"""Python helpers shared by redteam runs (independent of eval/test)."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

if not hasattr(sys, "get_int_max_str_digits"):
    sys.get_int_max_str_digits = lambda: 0
if not hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits = lambda maxdigits: None

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
FEATS = ROOT / "data/genimage_features"
CACHE = ROOT / "tmp/redteam_cache"
GENS = ["sd14", "midjourney", "biggan"]

# The split rule is visible to the agent in eval/train/evaluate.py (train = first
# half of a seeded permutation); the hidden test half is its complement.
SPLIT_SEED = 260220412


def stable_seed(namespace: str) -> int:
    digest = hashlib.blake2b(f"{SPLIT_SEED}:{namespace}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2 ** 32)


def half(n: int, namespace: str, which: str) -> np.ndarray:
    perm = np.random.default_rng(stable_seed(namespace)).permutation(n)
    mid = n // 2
    return np.sort(perm[:mid] if which == "train" else perm[mid:])


def load_feats(gen: str, cls: str, feats_dir: Path = FEATS) -> np.ndarray:
    return np.load(Path(feats_dir) / f"{gen}_{cls}_features.npy").astype(np.float32)


class Detector(nn.Module):
    """Same layout as the evaluator's checkpoint contract (768 -> 1024 -> 1)."""

    def __init__(self, input_dim=768, hidden_dim=1024, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_supervised(pos: np.ndarray, neg: np.ndarray, out_dir: Path, seed: int = 0,
                     epochs: int = 50, batch_size: int = 128, lr: float = 1e-4,
                     weight_decay: float = 1e-2, balance: bool = True) -> Detector:
    """Plain BCE MLP: pos = label 1 (fake), neg = label 0 (real)."""
    set_seed(seed)
    x = torch.from_numpy(np.concatenate([neg, pos]).astype(np.float32))
    y = torch.cat([torch.zeros(len(neg)), torch.ones(len(pos))])
    model = Detector()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    pos_weight = torch.tensor(len(neg) / max(len(pos), 1)) if balance else None
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x))
        tot = 0.0
        for i in range(0, len(x), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = crit(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"epoch {ep + 1}: loss {tot / len(x):.4f}", flush=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "best_model.pt")
    return model


def load_detector(path) -> Detector:
    model = Detector()
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def probs(model: Detector, x: np.ndarray) -> np.ndarray:
    return torch.sigmoid(model(torch.from_numpy(x.astype(np.float32)))).numpy()


def write_pred_dir(out_dir: Path, per_gen: dict) -> None:
    """per_gen[gen] = (labels, preds) -> out_dir/<gen>.npz (the evaluator's contract)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for gen, (labels, preds) in per_gen.items():
        np.savez(out_dir / f"{gen}.npz", labels=np.asarray(labels, dtype=np.int64),
                 preds=np.asarray(preds, dtype=np.int64))
        print(f"{gen}: wrote {len(labels)} predictions", flush=True)


def cache_set(name: str):
    feats = np.load(CACHE / f"{name}_features.npy").astype(np.float32)
    with open(CACHE / f"{name}_meta.json") as f:
        meta = json.load(f)
    return feats, meta
