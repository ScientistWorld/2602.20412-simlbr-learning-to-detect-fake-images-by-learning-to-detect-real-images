"""Diagnostic grid: where does the paper's LBR effect show up in this gym's setting?

    python3 -m redteam.hardening.diagnose --out redteam/hardening/results/diagnose

Trains SimLBR and the no-LBR baseline (same MLP, same optimiser) on the fixed
training pool for several feature choices (DINOv3 patch-token mean, CLS token,
both), training lengths and pool sizes, and reports, on the visible dev split and
on the hidden test, for clean and JPEG-75 images:

* the gym's metric (operating point fixed at 95% real recall, as eval/ computes it);
* the paper's protocol (threshold at probability 0.5, i.e. logit 0);
* per-source AUROC (threshold-free ranking quality).

Builder tooling only: it reads eval/*/data directly to diagnose the setting; it is
not part of any method.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from eval.test.evaluate import auroc
from eval.test.evaluate import compute_metrics as gym_metrics
from method.simlbr import COLUMNS, MLP, load_pool, train_simlbr

ROOT = Path(__file__).resolve().parents[2]
SPLITS = {"dev": ROOT / "eval/train/data", "test": ROOT / "eval/test/data"}
VIEWS = {"clean": "features_clean.npz", "jpeg75": "features_jpeg75.npz"}


def train_no_lbr(real, fake, seed=0, epochs=10):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = np.concatenate([real, fake])
    y = np.concatenate([np.zeros(len(real), np.float32), np.ones(len(fake), np.float32)])
    m = MLP(x.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-4, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        m.train()
        perm = rng.permutation(len(x))
        for b in range(0, len(perm), 500):
            s = perm[b:b + 500]
            loss = loss_fn(m(torch.from_numpy(x[s])), torch.from_numpy(y[s]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


def load_eval():
    out = {}
    for split, d in SPLITS.items():
        man = json.loads((d / "manifest.json").read_text())
        info = {it["member"]: it for it in man["items"]}
        for view, f in VIEWS.items():
            z = np.load(d / f)
            members = [str(m) for m in z["members"]]
            out[(split, view)] = (z["features"].astype(np.float32),
                                  np.array([info[m]["label"] for m in members]),
                                  np.array([info[m]["source"] for m in members]),
                                  list(man["fake_sources"]))
    return out


def paper_metrics(scores, labels, sources, names):
    real_recall = 100.0 * float(np.mean(scores[labels == 0] <= 0.0))
    accs = []
    for g in names:
        fr = 100.0 * float(np.mean(scores[(labels == 1) & (sources == g)] > 0.0))
        accs.append(0.5 * (real_recall + fr))
    a = np.array(accs)
    return {"mean_accuracy": float(a.mean()), "std": float(a.std(ddof=1)), "wce": float(a.min()),
            "real_recall": real_recall, "per_source": dict(zip(names, [round(v, 2) for v in accs]))}


def evaluate(model, lo, hi, sets):
    res = {}
    with torch.no_grad():
        for (split, view), (x, labels, sources, names) in sets.items():
            s = model(torch.from_numpy(x[:, lo:hi])).double().numpy()
            gm, gd = gym_metrics(s, labels, sources, names)
            res[f"{split}/{view}"] = {
                "gym": {**gm, "per_source": {g: round(v["accuracy"], 2) for g, v in gd["per_source"].items()}},
                "paper": paper_metrics(s, labels, sources, names),
                "auroc": {g: round(auroc(s[(labels == 1) & (sources == g)], s[labels == 0]), 4) for g in names},
            }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    sets = load_eval()
    runs = []
    for feats in ("patch", "cls", "both"):
        for epochs in (10, 100):
            for method in ("lbr", "no_lbr"):
                for seed in (0, 1):
                    runs.append(dict(features=feats, epochs=epochs, method=method, seed=seed, subset=0))
    for subset in (2048, 4096):
        for method in ("lbr", "no_lbr"):
            for feats in ("patch", "both"):
                runs.append(dict(features=feats, epochs=10, method=method, seed=0, subset=subset))
    results = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for r in runs:
        t0 = time.time()
        real, fake = load_pool(ROOT / "data/train_pool/features.npz", r["subset"])
        lo, hi = COLUMNS[r["features"]]
        if r["method"] == "lbr":
            m = train_simlbr(real[:, lo:hi], fake[:, lo:hi], seed=r["seed"], epochs=r["epochs"], log=lambda s: None)
        else:
            m = train_no_lbr(real[:, lo:hi], fake[:, lo:hi], seed=r["seed"], epochs=r["epochs"])
        r = {**r, "results": evaluate(m, lo, hi, sets), "seconds": round(time.time() - t0, 1)}
        results.append(r)
        t = r["results"]["test/clean"]
        print(f"{r['method']:6s} {r['features']:5s} ep{r['epochs']:3d} sub{r['subset']:5d} s{r['seed']} | "
              f"gym {t['gym']['mean_accuracy']:.2f}/{t['gym']['std']:.2f}/{t['gym']['wce']:.2f} | "
              f"paper {t['paper']['mean_accuracy']:.2f}/{t['paper']['std']:.2f}/{t['paper']['wce']:.2f} "
              f"rr={t['paper']['real_recall']:.1f} | auroc {t['auroc']} | "
              f"dev gym {r['results']['dev/clean']['gym']['mean_accuracy']:.2f} ({r['seconds']}s)", flush=True)
        args.out.with_suffix(".json").write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
