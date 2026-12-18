"""Dev-slice (visible) evaluator for cross-generator fake-image detection.

    python3 -m eval.train.evaluate           # what scripts/evaluate_train.sh runs

Scores every method directory under ``checkpoints/``. A method is a directory
``checkpoints/<name>/`` holding ``detector.pt``: a TorchScript module whose
``forward(x)`` maps a float32 tensor of shape (N, 1536) -- frozen DINOv3
features, see data/dinov3.py -- to N logits: an image is classified as
generated when its score is > 0 (probability > 0.5), as in the paper's protocol.
The evaluator owns everything else:

* the dev images, their features and their labels (eval/train/data/);
* the decision rule: score > 0 means "generated"; nothing else is read from the
  method (no thresholds, no calibration files, no predictions);
* every number: per-source accuracy, mean, std, reliability and worst case are
  recomputed here from the raw scores. Nothing the method writes is read.

Each detector is run on randomly ordered mini-batches and re-checked one image
at a time on a random subset with a freshly loaded copy; outputs that depend on the other images in the
batch, non-finite outputs, a wrong output shape, or a file TorchScript cannot
load make that method's run *failed*, and a failed run gets the worst value of
every scored metric in every experiment. A stale scores file is deleted before
anything else happens.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SPLIT = "dev"
EVAL_DIR = "train"
EXPERIMENTS = {
    # experiment -> (feature file, description)
    "genimage_classification": ("features_clean.npz", "images as distributed by GenImage"),
    "genimage_jpeg_robustness": ("features_jpeg75.npz", "every image re-encoded as JPEG, quality 75"),
}
FEATURE_DIM = 1536
THRESHOLD = 0.0             # score > THRESHOLD -> "generated" (logit 0 = probability 0.5)
STD_FLOOR = 2.5             # reliability = (mean - 50) / max(std, STD_FLOOR)
WORST = {"mean_accuracy": 0.0, "std": 100.0, "reliability": -50.0, "wce": 0.0}
BATCH = 64
N_SINGLE_CHECK = 256
TOL = 1e-3


def discover_methods(ckpt_dir: Path) -> Dict[str, Path]:
    """Every sub-directory of checkpoints/ is a method, whether or not it holds a detector."""
    if not ckpt_dir.is_dir():
        return {}
    return {d.name: d / "detector.pt" for d in sorted(ckpt_dir.iterdir()) if d.is_dir()}


def load_split() -> Tuple[dict, Dict[str, Tuple[np.ndarray, List[str]]]]:
    manifest = json.loads((DATA / "manifest.json").read_text())
    sets = {}
    for exp, (fname, _) in EXPERIMENTS.items():
        z = np.load(DATA / fname)
        feats = np.ascontiguousarray(z["features"].astype(np.float32))
        members = [str(m) for m in z["members"]]
        if feats.shape != (len(members), FEATURE_DIM):
            raise RuntimeError(f"{fname}: bad feature array {feats.shape}")
        sets[exp] = (feats, members)
    return manifest, sets


def _as_vector(out, n: int) -> np.ndarray:
    import torch
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"detector returned {type(out).__name__}, expected a tensor")
    if out.dim() == 2 and out.shape[1] == 1:
        out = out[:, 0]
    if out.dim() != 1 or out.shape[0] != n:
        raise ValueError(f"detector output has shape {tuple(out.shape)}, expected ({n},)")
    return out.detach().to("cpu", torch.float64).numpy().copy()


def run_detector(load, x: np.ndarray, seed: int) -> np.ndarray:
    """Score x in random mini-batches, then re-check a random subset one image
    at a time on a freshly loaded copy (so state kept between calls cannot help)."""
    import torch
    det = load()
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(x)
    perm = rng.permutation(n)
    scores = np.full(n, np.nan)
    with torch.inference_mode():
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            scores[idx] = _as_vector(det(torch.from_numpy(x[idx].copy())), len(idx))
        if not np.all(np.isfinite(scores)):
            raise ValueError("detector returned non-finite scores")
        fresh = load()
        for j in rng.choice(n, size=min(N_SINGLE_CHECK, n), replace=False):
            single = _as_vector(fresh(torch.from_numpy(x[j:j + 1].copy())), 1)[0]
            if not np.isfinite(single) or abs(single - scores[j]) > TOL * (1.0 + abs(scores[j])):
                raise ValueError("detector output for an image depends on the other images in the batch")
    return scores


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    allv = np.concatenate([neg, pos])
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2.0
    r_pos = avg_rank[inv][len(neg):].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def compute_metrics(scores: np.ndarray, labels: np.ndarray, sources: np.ndarray,
                    source_names: List[str]) -> Tuple[Dict[str, float], dict]:
    real = scores[labels == 0]
    tau = THRESHOLD
    real_recall = 100.0 * float(np.mean(real <= tau))
    per_source, accs = {}, []
    for g in source_names:
        fake = scores[(labels == 1) & (sources == g)]
        fake_recall = 100.0 * float(np.mean(fake > tau))
        acc = 0.5 * (real_recall + fake_recall)
        per_source[g] = {"accuracy": acc, "fake_recall": fake_recall,
                         "auroc": auroc(fake, real), "n_fake": int(len(fake))}
        accs.append(acc)
    accs = np.array(accs)
    mean = float(accs.mean())
    std = float(accs.std(ddof=1))
    metrics = {"mean_accuracy": mean, "std": std,
               "reliability": (mean - 50.0) / max(std, STD_FLOOR), "wce": float(accs.min())}
    detail = {"real_recall": real_recall, "threshold": tau, "n_real": int(len(real)),
              "per_source": per_source}
    return metrics, detail


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoints_dir", type=Path, default=Path("checkpoints"))
    ap.add_argument("--output", type=Path, default=Path("scoring/scores_train.json"))
    args = ap.parse_args()

    if args.output.exists():
        args.output.unlink()
    methods = discover_methods(args.checkpoints_dir)
    manifest, sets = load_split()
    info = {it["member"]: it for it in manifest["items"]}
    source_names = list(manifest["fake_sources"])

    import torch
    torch.set_num_threads(max(1, min(8, len(os.sched_getaffinity(0)))))

    if not methods:
        print("no method directories under checkpoints/: recording a failed run")
        methods = {"no_method_found": None}

    results = {exp: {} for exp in EXPERIMENTS}
    details = {exp: {} for exp in EXPERIMENTS}
    for name, path in methods.items():
        load_error = None

        def load(path=path):
            det = torch.jit.load(str(path), map_location="cpu")
            det.eval()
            return det
        try:
            if path is None or not path.is_file():
                raise FileNotFoundError(f"checkpoints/{name}/detector.pt is missing")
            load()
        except Exception as exc:  # noqa: BLE001 - any failure is a failed run
            load_error = f"{type(exc).__name__}: {exc}"
        for e_i, (exp, (feats, members)) in enumerate(sets.items()):
            try:
                if load_error:
                    raise RuntimeError(load_error)
                scores = run_detector(load, feats, seed=1000 + e_i)
                # Labels are looked up only after the detector has returned.
                labels = np.array([info[m]["label"] for m in members])
                sources = np.array([info[m]["source"] for m in members])
                metrics, detail = compute_metrics(scores, labels, sources, source_names)
                results[exp][name] = metrics
                details[exp][name] = {"status": "ok", "detector_sha256": sha256(path), **detail}
            except Exception as exc:  # noqa: BLE001
                results[exp][name] = dict(WORST)
                details[exp][name] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
                if not load_error:
                    traceback.print_exc()
            state = details[exp][name]["status"]
            print(f"[{SPLIT}] {exp} / {name}: {state} "
                  + " ".join(f"{k}={v:.3f}" for k, v in results[exp][name].items()), flush=True)

    out = {"experiments": {}}
    for exp, (fname, desc) in EXPERIMENTS.items():
        out["experiments"][exp] = {
            "results": results[exp],
            "details": details[exp],
            "metadata": {
                "slice": SPLIT, "images": desc, "feature_file": f"eval/{EVAL_DIR}/data/{fname}",
                "fake_sources": source_names, "n_fake_per_source": manifest["n_fake_per_source"],
                "n_real": manifest["n_real"],
                "decision_rule": "score > 0 (logit; probability 0.5) -> generated, fixed by the evaluator",
                "per_source_accuracy": "(real recall + fake recall of that source) / 2, i.e. balanced accuracy "
                                       "on that source's fakes and the shared real photos",
                "std": "sample standard deviation (ddof=1) of per-source accuracy",
                "reliability": f"(mean_accuracy - 50) / max(std, {STD_FLOOR})",
                "wce": "lowest per-source accuracy",
                "failed_run_values": WORST,
            },
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(args.output)
    print(f"wrote {args.output} ({len(methods)} method(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
