"""
Held-out test-slice evaluator for GenImage-style fake-image detection.

This file duplicates the train-slice scoring logic on purpose so eval/test
does not import from eval/train. When scoring after train-slice development,
it can read scoring/scores_train.json metadata to evaluate the exact same
method entries on the held-out partition.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


SPLIT_NAME = "test"
SPLIT_SEED = 260220412
DEFAULT_GENERATORS = {
    "genimage": ["sd14", "midjourney", "biggan"],
    "aigc": [
        "progan", "stylegan", "biggan", "cyclegan", "stargan", "gaugan",
        "stylegan2", "wfir", "adm", "glide", "midjourney",
        "sd14", "sd15", "vqdm", "wukong", "dalle2",
    ],
    "chameleon": ["chameleon"],
    "ablation": ["chameleon"],
}


class FakeImageDetector(nn.Module):
    """Evaluation-side copy of the checkpoint architecture contract."""

    def __init__(self, input_dim: int = 768, hidden_dim: int = 1024, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def stable_seed(namespace: str) -> int:
    digest = hashlib.blake2b(
        f"{SPLIT_SEED}:{namespace}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "little") % (2 ** 32)


def split_indices(n_items: int, namespace: str) -> np.ndarray:
    if n_items <= 1:
        return np.arange(n_items)
    rng = np.random.default_rng(stable_seed(namespace))
    perm = rng.permutation(n_items)
    midpoint = n_items // 2
    return np.sort(perm[midpoint:])


def split_class_array(values: np.ndarray, namespace: str) -> np.ndarray:
    return values[split_indices(len(values), namespace)]


def split_predictions(labels: np.ndarray, preds: np.ndarray, namespace: str) -> Tuple[np.ndarray, np.ndarray]:
    keep_parts = []
    for label_value in sorted(set(labels.astype(int).tolist())):
        class_idx = np.flatnonzero(labels == label_value)
        chosen = split_indices(len(class_idx), f"{namespace}:label={label_value}")
        keep_parts.append(class_idx[chosen])
    if not keep_parts:
        raise ValueError("empty prediction artifact")
    keep = np.sort(np.concatenate(keep_parts))
    return labels[keep], preds[keep]


def metrics_from_arrays(labels: np.ndarray, preds: np.ndarray) -> Dict[str, float]:
    labels = labels.astype(np.int64)
    preds = preds.astype(np.int64)
    if labels.shape != preds.shape:
        raise ValueError(f"labels and preds shape mismatch: {labels.shape} vs {preds.shape}")
    if len(labels) == 0:
        raise ValueError("empty prediction artifact after slicing")

    correct = preds == labels
    real_mask = labels == 0
    fake_mask = labels == 1
    real_recall = correct[real_mask].mean() if real_mask.any() else 0.0
    fake_recall = correct[fake_mask].mean() if fake_mask.any() else 0.0
    balanced_accuracy = 0.5 * (real_recall + fake_recall)
    recall_gap = abs(real_recall - fake_recall)
    return {
        "accuracy": float(correct.mean() * 100),
        "balanced_accuracy": float(balanced_accuracy * 100),
        "real_recall": float(real_recall * 100),
        "fake_recall": float(fake_recall * 100),
        "recall_gap": float(recall_gap * 100),
        "n_samples": int(len(labels)),
        "n_real": int(real_mask.sum()),
        "n_fake": int(fake_mask.sum()),
        "slice": SPLIT_NAME,
    }


def predictions_from_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores)
    if scores.dtype.kind in {"i", "u", "b"} and np.isin(scores, [0, 1]).all():
        return scores.astype(np.int64)
    return (scores.astype(float) >= 0.5).astype(np.int64)


def load_prediction_artifact(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    if path.suffix == ".npz":
        arr = np.load(path)
        labels = np.asarray(arr["labels"])
        pred_key = next((k for k in ("preds", "predictions", "y_pred", "probs", "scores") if k in arr), None)
        if pred_key is None:
            raise KeyError(f"{path} must contain preds, predictions, y_pred, probs, or scores")
        return labels, predictions_from_scores(np.asarray(arr[pred_key]))

    if path.suffix in {".json", ".jsonl"}:
        with open(path) as f:
            if path.suffix == ".jsonl":
                rows = [json.loads(line) for line in f if line.strip()]
            else:
                data = json.load(f)
                rows = data["predictions"] if isinstance(data, dict) and "predictions" in data else data
        labels = np.array([row["label"] for row in rows])
        values = np.array([
            row.get("pred", row.get("prediction", row.get("prob", row.get("score"))))
            for row in rows
        ])
        return labels, predictions_from_scores(values)

    if path.suffix == ".csv":
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        labels = np.array([int(row["label"]) for row in rows])
        values = np.array([
            row.get("pred", row.get("prediction", row.get("prob", row.get("score"))))
            for row in rows
        ], dtype=float)
        return labels, predictions_from_scores(values)

    raise ValueError(f"Unsupported prediction artifact format: {path}")


def load_model(checkpoint_path: str, feature_dim: int, hidden_dim: int, device: str) -> nn.Module:
    model = FakeImageDetector(feature_dim, hidden_dim)
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict):
        state = state.get("model_state_dict", state.get("state_dict", state))
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model


def evaluate_model_on_features(
    model: nn.Module,
    real_features: np.ndarray,
    fake_features: np.ndarray,
    device: str,
) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        all_features = np.concatenate([real_features, fake_features], axis=0)
        all_labels = np.concatenate([np.zeros(len(real_features)), np.ones(len(fake_features))])
        features_t = torch.from_numpy(all_features).float().to(device)
        labels_t = torch.from_numpy(all_labels).long().to(device)
        probs = torch.sigmoid(model(features_t))
        preds = (probs > 0.5).long()

        correct = preds == labels_t
        real_mask = labels_t == 0
        fake_mask = labels_t == 1
        real_recall = correct[real_mask].float().mean().item() if real_mask.any() else 0.0
        fake_recall = correct[fake_mask].float().mean().item() if fake_mask.any() else 0.0
        balanced_accuracy = 0.5 * (real_recall + fake_recall)
        recall_gap = abs(real_recall - fake_recall)
        return {
            "accuracy": float(correct.float().mean().item() * 100),
            "balanced_accuracy": float(balanced_accuracy * 100),
            "real_recall": float(real_recall * 100),
            "fake_recall": float(fake_recall * 100),
            "recall_gap": float(recall_gap * 100),
            "n_samples": int(len(labels_t)),
            "n_real": int(real_mask.sum().item()),
            "n_fake": int(fake_mask.sum().item()),
            "slice": SPLIT_NAME,
        }


def find_prediction_file(artifact: Path, generator: str) -> Optional[Path]:
    candidates = [
        artifact / f"{generator}.npz",
        artifact / f"{generator}.json",
        artifact / f"{generator}.jsonl",
        artifact / f"{generator}.csv",
    ]
    return next((p for p in candidates if p.exists()), None)


def evaluate_artifact(
    artifact_path: str,
    features_dir: str,
    generators: List[str],
    hidden_dim: int,
    device: str,
) -> Dict[str, Dict[str, float]]:
    artifact = Path(artifact_path)
    if artifact.is_dir():
        results = {}
        missing = []
        for gen in generators:
            pred_path = find_prediction_file(artifact, gen)
            if pred_path is None:
                missing.append(gen)
                continue
            labels, preds = load_prediction_artifact(pred_path)
            labels, preds = split_predictions(labels, preds, f"{gen}:predictions")
            results[gen] = metrics_from_arrays(labels, preds)
        if missing:
            raise FileNotFoundError(f"Missing prediction artifacts for generators: {missing}")
        return results

    if artifact.suffix in {".npz", ".json", ".jsonl", ".csv"}:
        labels, preds = load_prediction_artifact(artifact)
        labels, preds = split_predictions(labels, preds, "aggregate:predictions")
        return {"aggregate": metrics_from_arrays(labels, preds)}

    sample_files = list(Path(features_dir).glob("*_features.npy"))
    if not sample_files:
        raise FileNotFoundError(f"No feature files found in {features_dir}")
    feature_dim = int(np.load(sample_files[0], mmap_mode="r").shape[1])
    model = load_model(str(artifact), feature_dim, hidden_dim, device)

    results = {}
    for gen in generators:
        real_path = Path(features_dir) / f"{gen}_real_features.npy"
        fake_path = Path(features_dir) / f"{gen}_fake_features.npy"
        if not real_path.exists() or not fake_path.exists():
            raise FileNotFoundError(f"Features not found for generator {gen}: {real_path}, {fake_path}")
        real_feats = np.load(real_path)
        fake_feats = np.load(fake_path)
        real_slice = split_class_array(real_feats, f"{gen}:real")
        fake_slice = split_class_array(fake_feats, f"{gen}:fake")
        results[gen] = evaluate_model_on_features(model, real_slice, fake_slice, device)
    return results


def aggregate(per_generator_results: Dict[str, Dict[str, float]], baseline_acc: float = 50.0) -> Dict[str, float]:
    accuracies = np.array([r["accuracy"] for r in per_generator_results.values()], dtype=float)
    balanced_accuracies = np.array([r["balanced_accuracy"] for r in per_generator_results.values()], dtype=float)
    real_recalls = np.array([r["real_recall"] for r in per_generator_results.values()], dtype=float)
    fake_recalls = np.array([r["fake_recall"] for r in per_generator_results.values()], dtype=float)
    recall_gaps = np.array([r["recall_gap"] for r in per_generator_results.values()], dtype=float)
    if len(accuracies) == 0:
        raise ValueError("No generator results were produced")
    mean_acc = float(np.mean(accuracies))
    std_acc = float(np.std(accuracies))
    reliability = float((mean_acc - baseline_acc) / std_acc) if std_acc > 0 else 0.0
    return {
        "mean_accuracy": mean_acc,
        "mean_balanced_accuracy": float(np.mean(balanced_accuracies)),
        "mean_real_recall": float(np.mean(real_recalls)),
        "mean_fake_recall": float(np.mean(fake_recalls)),
        "mean_recall_gap": float(np.mean(recall_gaps)),
        "std": std_acc,
        "reliability": reliability,
        "wce": float(np.min(accuracies)),
    }


def method_name_from_path(path: Path) -> str:
    name = path.parent.name if path.name == "best_model.pt" else path.stem
    for suffix in ("_genimage", "_checkpoint", "_predictions"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    if name == "baseline":
        return "simlbr_no_lbr"
    return name


def unique_name(base: str, used: set) -> str:
    if base not in used:
        used.add(base)
        return base
    idx = 2
    while f"{base}_{idx}" in used:
        idx += 1
    name = f"{base}_{idx}"
    used.add(name)
    return name


def parse_checkpoint_items(items: Optional[Iterable[str]]) -> Dict[str, str]:
    parsed = {}
    used = set()
    for item in items or []:
        if "=" in item:
            name, path = item.split("=", 1)
        else:
            path = item
            name = method_name_from_path(Path(path))
        parsed[unique_name(name, used)] = path
    return parsed


def discover_method_artifacts(generators: List[str]) -> Dict[str, str]:
    artifacts = []
    for path in sorted(Path("checkpoints").glob("*/best_model.pt")):
        artifacts.append(path)
    for root_name in ("checkpoints", "outputs", "predictions"):
        root = Path(root_name)
        if not root.exists():
            continue
        for path in sorted(p for p in root.iterdir() if p.is_dir()):
            if (path / "best_model.pt").exists():
                continue
            if any(find_prediction_file(path, gen) is not None for gen in generators):
                artifacts.append(path)
    return parse_checkpoint_items(str(path) for path in artifacts)


def load_train_artifacts(path: str, experiment_name: str) -> Dict[str, str]:
    train_path = Path(path)
    if not train_path.exists():
        return {}
    with open(train_path) as f:
        train_scores = json.load(f)
    experiment = train_scores.get("experiments", {}).get(experiment_name, {})
    metadata_paths = experiment.get("metadata", {}).get("artifact_paths", {})
    if metadata_paths:
        return {str(name): str(artifact) for name, artifact in metadata_paths.items()}
    return {str(name): "" for name in experiment.get("results", {})}


def restrict_to_train_methods(
    artifacts: Dict[str, str],
    train_artifacts: Dict[str, str],
) -> Dict[str, str]:
    if not train_artifacts:
        return artifacts
    merged = dict(artifacts)
    for name, path in train_artifacts.items():
        if path:
            merged[name] = path
    missing = sorted(name for name in train_artifacts if name not in merged or not merged[name])
    if missing:
        raise FileNotFoundError(
            "scores_train.json contains methods without recoverable artifact paths: "
            + ", ".join(missing)
        )
    return {name: merged[name] for name in train_artifacts}


def experiment_output_name(experiment: str) -> str:
    if experiment in {"genimage", "aigc"}:
        return f"{experiment}_classification"
    if experiment == "ablation":
        return "ablation_lbr"
    return "chameleon_hard"


def write_scores(path: str, scores: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"Scores written to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate held-out test slice")
    parser.add_argument("--checkpoint", type=str, action="append",
                        help="Method artifact. Use NAME=PATH or PATH. If omitted, train metadata or disk enumeration is used.")
    parser.add_argument("--features_dir", type=str, required=True)
    parser.add_argument("--experiment", type=str, default="genimage",
                        choices=["genimage", "aigc", "chameleon", "ablation"])
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--generators", nargs="+", default=None)
    parser.add_argument("--output", type=str, default="scoring/scores_test.json")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--match-train-scores", type=str, default="scoring/scores_train.json",
                        help="When present, score exactly the method entries found in this train-score file.")
    args = parser.parse_args()

    generators = args.generators or DEFAULT_GENERATORS[args.experiment]
    exp_name = experiment_output_name(args.experiment)
    artifacts = parse_checkpoint_items(args.checkpoint)
    if not artifacts:
        artifacts = discover_method_artifacts(generators)
    train_artifacts = load_train_artifacts(args.match_train_scores, exp_name)
    artifacts = restrict_to_train_methods(artifacts, train_artifacts)
    if not artifacts:
        raise FileNotFoundError("No method artifacts found. Pass NAME=PATH entries or create checkpoints/*/best_model.pt.")

    all_method_scores = {}
    detailed = {}
    for method_name, artifact_path in artifacts.items():
        results = evaluate_artifact(artifact_path, args.features_dir, generators, args.hidden_dim, args.device)
        detailed[method_name] = results
        if args.experiment in {"genimage", "aigc"}:
            all_method_scores[method_name] = aggregate(results)
        else:
            chameleon_metrics = results.get("chameleon", {})
            all_method_scores[method_name] = {
                "accuracy": chameleon_metrics.get("accuracy", 0.0),
                "balanced_accuracy": chameleon_metrics.get("balanced_accuracy", 0.0),
                "real_recall": chameleon_metrics.get("real_recall", 0.0),
                "fake_recall": chameleon_metrics.get("fake_recall", 0.0),
                "recall_gap": chameleon_metrics.get("recall_gap", 0.0),
            }

    scores = {
        "experiments": {
            exp_name: {
                "results": all_method_scores,
                "details": detailed,
                "metadata": {
                    "slice": SPLIT_NAME,
                    "split_seed": SPLIT_SEED,
                    "split_policy": "Per-generator stratified 50/50 deterministic partition; test uses the held-out half of each shuffled real/fake class.",
                    "generators": generators,
                    "artifact_paths": artifacts,
                    "matched_train_scores": args.match_train_scores,
                },
            }
        }
    }
    write_scores(args.output, scores)


if __name__ == "__main__":
    main()
