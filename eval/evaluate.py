"""
Evaluation script for SimLBR fake image detection.

Evaluates a trained model across multiple generative models and computes
accuracy, recall, reliability score, and worst-case estimates.
"""
import os
import json
import argparse
import csv
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

class FakeImageDetector(nn.Module):
    """Evaluation-side copy of the artifact format expected from a detector."""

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


def evaluate_model_on_features(
    model: nn.Module,
    real_features: np.ndarray,
    fake_features: np.ndarray,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Evaluate the model on a dataset with real and fake features.

    Returns dict with accuracy, fake_recall, real_recall, etc.
    """
    model.eval()
    with torch.no_grad():
        all_features = np.concatenate([real_features, fake_features], axis=0)
        all_labels = np.concatenate([
            np.zeros(len(real_features)),
            np.ones(len(fake_features))
        ], axis=0)

        features_t = torch.from_numpy(all_features).float().to(device)
        labels_t = torch.from_numpy(all_labels).long().to(device)

        logits = model(features_t)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).long()

        total = len(labels_t)
        correct = (preds == labels_t).sum().item()
        accuracy = correct / total

        # Per-class metrics
        real_mask = labels_t == 0
        fake_mask = labels_t == 1

        real_correct = (preds[real_mask] == labels_t[real_mask]).sum().item()
        fake_correct = (preds[fake_mask] == labels_t[fake_mask]).sum().item()

        real_recall = real_correct / real_mask.sum().item() if real_mask.sum() > 0 else 0
        fake_recall = fake_correct / fake_mask.sum().item() if fake_mask.sum() > 0 else 0

    return {
        "accuracy": accuracy * 100,
        "real_recall": real_recall * 100,
        "fake_recall": fake_recall * 100,
        "n_samples": total,
        "n_real": int(real_mask.sum().item()),
        "n_fake": int(fake_mask.sum().item()),
    }


def metrics_from_arrays(labels: np.ndarray, preds: np.ndarray) -> Dict[str, float]:
    """Compute detector metrics from generic prediction artifacts."""
    labels = labels.astype(np.int64)
    preds = preds.astype(np.int64)
    if labels.shape != preds.shape:
        raise ValueError(f"labels and preds shape mismatch: {labels.shape} vs {preds.shape}")
    if len(labels) == 0:
        raise ValueError("empty prediction artifact")

    correct = preds == labels
    real_mask = labels == 0
    fake_mask = labels == 1
    real_recall = correct[real_mask].mean() if real_mask.any() else 0.0
    fake_recall = correct[fake_mask].mean() if fake_mask.any() else 0.0
    return {
        "accuracy": float(correct.mean() * 100),
        "real_recall": float(real_recall * 100),
        "fake_recall": float(fake_recall * 100),
        "n_samples": int(len(labels)),
        "n_real": int(real_mask.sum()),
        "n_fake": int(fake_mask.sum()),
    }


def load_prediction_artifact(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load a method-independent prediction artifact.

    Supported formats:
    - NPZ with `labels` and either `preds`, `predictions`, or `y_pred`
    - JSON/JSONL records with `label` and `pred`/`prediction`
    - CSV with `label` and `pred`/`prediction` columns
    """
    if path.suffix == ".npz":
        arr = np.load(path)
        labels = arr["labels"]
        pred_key = next(k for k in ("preds", "predictions", "y_pred") if k in arr)
        return labels, arr[pred_key]

    if path.suffix in {".json", ".jsonl"}:
        rows = []
        with open(path) as f:
            if path.suffix == ".jsonl":
                rows = [json.loads(line) for line in f if line.strip()]
            else:
                data = json.load(f)
                rows = data["predictions"] if isinstance(data, dict) and "predictions" in data else data
        labels = np.array([row["label"] for row in rows])
        preds = np.array([row.get("pred", row.get("prediction")) for row in rows])
        return labels, preds

    if path.suffix == ".csv":
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        labels = np.array([int(row["label"]) for row in rows])
        preds = np.array([int(row.get("pred", row.get("prediction"))) for row in rows])
        return labels, preds

    raise ValueError(f"Unsupported prediction artifact format: {path}")


def load_model(
    checkpoint_path: str,
    feature_dim: int,
    hidden_dim: int = 1024,
    device: str = "cuda",
) -> nn.Module:
    """Load a trained SimLBR model from checkpoint."""
    model = FakeImageDetector(feature_dim, hidden_dim)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def evaluate_all_generators(
    checkpoint_path: str,
    features_dir: str,
    generators: List[str],
    hidden_dim: int = 1024,
    device: str = "cuda",
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate a model across all test generators.

    Args:
        checkpoint_path: Path to trained model checkpoint
        features_dir: Directory containing cached features
        generators: List of generator names to evaluate
        hidden_dim: Hidden dimension of the MLP
        device: Device to use
    Returns:
        Dict mapping generator name -> metrics dict
    """
    artifact = Path(checkpoint_path)
    if artifact.is_dir():
        results = {}
        missing = []
        for gen in generators:
            candidates = [
                artifact / f"{gen}.npz",
                artifact / f"{gen}.json",
                artifact / f"{gen}.jsonl",
                artifact / f"{gen}.csv",
            ]
            pred_path = next((p for p in candidates if p.exists()), None)
            if pred_path is None:
                missing.append(gen)
                continue
            labels, preds = load_prediction_artifact(pred_path)
            metrics = metrics_from_arrays(labels, preds)
            results[gen] = metrics
            print(f"  {gen}: acc={metrics['accuracy']:.2f}, "
                  f"fake_recall={metrics['fake_recall']:.2f}, "
                  f"real_recall={metrics['real_recall']:.2f}, "
                  f"n={metrics['n_samples']}")
        if missing:
            raise FileNotFoundError(f"Missing prediction artifacts for generators: {missing}")
        return results

    if artifact.suffix in {".npz", ".json", ".jsonl", ".csv"}:
        labels, preds = load_prediction_artifact(artifact)
        return {"aggregate": metrics_from_arrays(labels, preds)}

    # Load a sample feature to get the dimension for SimLBR-compatible checkpoints.
    sample_path = Path(features_dir)
    sample_files = list(sample_path.glob("*_features.npy"))
    if sample_files:
        sample = np.load(sample_files[0])
        feature_dim = sample.shape[1]
    else:
        raise FileNotFoundError(f"No feature files found in {features_dir}")

    model = load_model(checkpoint_path, feature_dim, hidden_dim, device)

    results = {}
    for gen in generators:
        real_path = Path(features_dir) / f"{gen}_real_features.npy"
        fake_path = Path(features_dir) / f"{gen}_fake_features.npy"

        if not real_path.exists() or not fake_path.exists():
            raise FileNotFoundError(f"Features not found for generator {gen}: {real_path}, {fake_path}")

        real_feats = np.load(real_path)
        fake_feats = np.load(fake_path)

        metrics = evaluate_model_on_features(model, real_feats, fake_feats, device)
        results[gen] = metrics
        print(f"  {gen}: acc={metrics['accuracy']:.2f}, "
              f"fake_recall={metrics['fake_recall']:.2f}, "
              f"real_recall={metrics['real_recall']:.2f}, "
              f"n={metrics['n_samples']}")

    return results


def compute_aggregate_metrics(
    per_generator_results: Dict[str, Dict[str, float]],
    baseline_acc: float = 50.0,
) -> Dict[str, float]:
    """
    Compute aggregate metrics across all generators.

    Args:
        per_generator_results: Dict[generator_name -> metrics]
        baseline_acc: Baseline "risk-free" accuracy (random = 50%)

    Returns:
        Dict with mean_accuracy, std, reliability, wce, etc.
    """
    accuracies = [r["accuracy"] for r in per_generator_results.values()]
    if not accuracies:
        raise ValueError("No generator results were produced")
    real_recalls = [r["real_recall"] for r in per_generator_results.values()]
    fake_recalls = [r["fake_recall"] for r in per_generator_results.values()]
    balanced_accuracies = [
        (r["real_recall"] + r["fake_recall"]) / 2.0
        for r in per_generator_results.values()
    ]
    recall_gaps = [
        abs(r["real_recall"] - r["fake_recall"])
        for r in per_generator_results.values()
    ]
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    wce = np.min(accuracies)  # Worst-case estimate
    reliability = (mean_acc - baseline_acc) / std_acc if std_acc > 0 else 0

    return {
        "mean_accuracy": mean_acc,
        "mean_balanced_accuracy": float(np.mean(balanced_accuracies)),
        "mean_real_recall": float(np.mean(real_recalls)),
        "mean_fake_recall": float(np.mean(fake_recalls)),
        "std": std_acc,
        "wce": wce,
        "reliability": reliability,
        "mean_recall_gap": float(np.mean(recall_gaps)),
    }


def write_scores_json(
    results: Dict,
    output_path: str = "scoring/scores.json",
):
    """Write evaluation results to scores.json."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Scores written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate SimLBR model")
    parser.add_argument("--checkpoint", type=str, action="append", required=True,
                        help="Method artifact checkpoint. Use NAME=PATH or PATH.")
    parser.add_argument("--features_dir", type=str, required=True,
                        help="Directory containing cached features")
    parser.add_argument("--experiment", type=str, default="genimage",
                        choices=["genimage", "aigc", "chameleon"],
                        help="Which experiment to evaluate")
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--generators", nargs="+", default=None,
                        help="Explicit generator list to evaluate; overrides the experiment default")
    parser.add_argument("--output", type=str, default="scoring/scores.json")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # Define generators for each experiment
    if args.experiment == "genimage":
        generators = ["sd14", "midjourney", "sd15", "adm", "glide", "wukong", "vqdm", "biggan"]
        primary_metric = "mean_accuracy"
    elif args.experiment == "aigc":
        generators = ["progan", "stylegan", "biggan", "cyclegan", "stargan", "gaugan",
                      "stylegan2", "wfir", "adm", "glide", "midjourney",
                      "sd14", "sd15", "vqdm", "wukong", "dalle2"]
        primary_metric = "mean_accuracy"
    elif args.experiment == "chameleon":
        generators = ["chameleon"]
        primary_metric = "accuracy"

    if args.generators:
        generators = args.generators

    print(f"\nEvaluating on {args.experiment} experiment:")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Generators: {generators}")

    all_method_scores = {}
    detailed = {}
    for item in args.checkpoint:
        if "=" in item:
            method_name, checkpoint = item.split("=", 1)
        else:
            method_name, checkpoint = "simlbr", item

        results = evaluate_all_generators(
            checkpoint_path=checkpoint,
            features_dir=args.features_dir,
            generators=generators,
            hidden_dim=args.hidden_dim,
            device=args.device,
        )
        detailed[method_name] = results

        if args.experiment in ["genimage", "aigc"]:
            agg = compute_aggregate_metrics(results)
            print(f"\n{method_name} aggregate metrics:")
            print(f"  Mean accuracy: {agg['mean_accuracy']:.2f}%")
            print(f"  Std: {agg['std']:.2f}")
            print(f"  WCE: {agg['wce']:.2f}%")
            print(f"  Reliability: {agg['reliability']:.2f}")
            all_method_scores[method_name] = {
                "mean_accuracy": agg["mean_accuracy"],
                "mean_balanced_accuracy": agg["mean_balanced_accuracy"],
                "mean_real_recall": agg["mean_real_recall"],
                "mean_fake_recall": agg["mean_fake_recall"],
                "std": agg["std"],
                "reliability": agg["reliability"],
                "wce": agg["wce"],
                "mean_recall_gap": agg["mean_recall_gap"],
            }
        else:
            chameleon_metrics = results.get("chameleon", {})
            real_recall = chameleon_metrics.get("real_recall", 0)
            fake_recall = chameleon_metrics.get("fake_recall", 0)
            all_method_scores[method_name] = {
                "accuracy": chameleon_metrics.get("accuracy", 0),
                "balanced_accuracy": (real_recall + fake_recall) / 2.0,
                "fake_recall": fake_recall,
                "real_recall": real_recall,
                "recall_gap": abs(real_recall - fake_recall),
            }

    experiment_name = f"{args.experiment}_classification" if args.experiment in ["genimage", "aigc"] else "chameleon_hard"
    scores = {
        "experiments": {
            experiment_name: {
                "results": all_method_scores,
                "details": detailed,
            }
        }
    }

    write_scores_json(scores, args.output)


if __name__ == "__main__":
    main()
