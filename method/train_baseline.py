"""
Baseline training: MLP WITHOUT Latent Blending Regularization.

This is identical to the SimLBR MLP but trained on real/fake features directly,
without the LBR blending step. Used for ablation comparison.
"""
import os
import sys
import json
import argparse
import random
import numpy as np
from pathlib import Path

if not hasattr(sys, "get_int_max_str_digits"):
    # Some cluster Python builds omit these CPython helpers while recent
    # PyTorch imports them through torch._dynamo during optimizer setup.
    sys.get_int_max_str_digits = lambda: 0
if not hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits = lambda maxdigits: None

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from method.model import FakeImageDetector


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_baseline(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    hidden_dim: int = 1024,
    dropout: float = 0.3,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    batch_size: int = 500,
    max_epochs: int = 10,
    patience: int = 3,
    device: str = "cuda",
    output_path: str = "checkpoints/baseline",
    seed: int = 42,
):
    """
    Train a standard MLP baseline (no LBR).
    """
    set_seed(seed)
    os.makedirs(output_path, exist_ok=True)

    print(f"Real features: {real_features.shape}")
    print(f"Fake features: {fake_features.shape}")

    # Create dataset: all real = 0, all fake = 1
    all_features = np.concatenate([real_features, fake_features], axis=0)
    all_labels = np.concatenate([
        np.zeros(len(real_features)),
        np.ones(len(fake_features))
    ], axis=0)

    dataset = TensorDataset(
        torch.from_numpy(all_features).float(),
        torch.from_numpy(all_labels).long()
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    input_dim = real_features.shape[1]
    model = FakeImageDetector(input_dim, hidden_dim, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_acc = 0.0
    patience_counter = 0

    for epoch in range(max_epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for features, labels in tqdm(loader, desc=f"Baseline Epoch {epoch+1}/{max_epochs}"):
            features = features.to(device)
            labels = labels.float().to(device)

            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct += (preds == labels).sum().item()
            total += len(labels)

        acc = correct / total
        avg_loss = total_loss / total
        print(f"Epoch {epoch+1}: loss={avg_loss:.4f}, acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(output_path, "best_model.pt"))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if not os.path.exists(os.path.join(output_path, "best_model.pt")):
        torch.save(model.state_dict(), os.path.join(output_path, "best_model.pt"))

    print(f"Baseline training complete. Best acc: {best_acc:.4f}")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_features", type=str, required=True)
    parser.add_argument("--fake_features", type=str, required=True)
    parser.add_argument("--output", type=str, default="checkpoints/baseline")
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--batch_size", type=int, default=500)
    parser.add_argument("--max_epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    real_feats = np.load(args.real_features)
    fake_feats = np.load(args.fake_features)

    train_baseline(
        real_features=real_feats,
        fake_features=fake_feats,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        device=args.device,
        output_path=args.output,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
