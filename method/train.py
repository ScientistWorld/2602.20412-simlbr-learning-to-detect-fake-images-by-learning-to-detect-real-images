"""
Training script for SimLBR with Latent Blending Regularization.

Usage:
    python -m method.train --dataset genimage --train_generator sd14 \
        --features_dir data/genimage_features --output checkpoints/simlbr_genimage

The training follows the paper's setup:
1. Pre-extract DINOv3 features for all training images
2. Train the MLP with LBR using BCE loss
3. Evaluate on held-out generators
"""
import os
import sys
import json
import argparse
import random
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional

if not hasattr(sys, "get_int_max_str_digits"):
    # Some cluster Python builds omit these CPython helpers while recent
    # PyTorch imports them through torch._dynamo during optimizer setup.
    sys.get_int_max_str_digits = lambda: 0
if not hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits = lambda maxdigits: None

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from method.model import FakeImageDetector


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_alpha(alpha_max: float = 0.8, batch_size: int = 1) -> torch.Tensor:
    """
    Sample alpha from Uniform(0.5, alpha_max).
    Per the paper: "we sample α from Uniform(0.5, B) where B=0.8"
    """
    alphas = torch.rand(batch_size) * (alpha_max - 0.5) + 0.5
    return alphas


def lbr_forward(
    real_features: torch.Tensor,
    fake_features: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """
    Latent Blending Regularization forward pass.

    L = alpha * L_real + (1 - alpha) * L_fake

    The blended features are labeled as "fake" during training.
    This forces the model to learn a tight boundary around real images.
    """
    # Ensure alpha is on the same device as features
    alpha = alpha.to(real_features.device).view(-1, 1)
    blended = alpha * real_features + (1 - alpha) * fake_features
    return blended


class SimLBRDataset(torch.utils.data.TensorDataset):
    """
    Dataset that supports Latent Blending Regularization.

    Each epoch contains clean real samples, clean fake samples, and an added
    LBR stream where a real feature is blended with a fake feature and labeled
    fake. This preserves the supervised BCE terms while adding the paper's
    latent blending regularizer.
    """

    def __init__(
        self,
        real_features: np.ndarray,
        fake_features: np.ndarray,
        alpha_max: float = 0.8,
    ):
        super().__init__()
        self.real_features = torch.from_numpy(real_features).float()
        self.fake_features = torch.from_numpy(fake_features).float()
        self.alpha_max = alpha_max
        self.n_real = len(self.real_features)
        self.n_fake = len(self.fake_features)

    def __len__(self):
        return self.n_real + self.n_fake + self.n_real

    def __getitem__(self, idx: int):
        if idx < self.n_real:
            return self.real_features[idx], torch.tensor(0)

        if idx < self.n_real + self.n_fake:
            fake_idx = idx - self.n_real
            return self.fake_features[fake_idx], torch.tensor(1)

        real_idx = idx - self.n_real - self.n_fake
        fake_idx = random.randint(0, self.n_fake - 1)
        real_feat = self.real_features[real_idx]
        fake_feat = self.fake_features[fake_idx]
        alpha = sample_alpha(self.alpha_max).item()
        blended = alpha * real_feat + (1 - alpha) * fake_feat
        return blended, torch.tensor(1)


def train_simlbr(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    val_real_features: Optional[np.ndarray] = None,
    val_fake_features: Optional[np.ndarray] = None,
    hidden_dim: int = 1024,
    dropout: float = 0.3,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    batch_size: int = 500,
    max_epochs: int = 10,
    patience: int = 3,
    device: str = "cuda",
    output_path: str = "checkpoints/simlbr",
    seed: int = 42,
    alpha_max: float = 0.8,
):
    """
    Train SimLBR with Latent Blending Regularization.
    """
    set_seed(seed)
    os.makedirs(output_path, exist_ok=True)

    print(f"Real features: {real_features.shape}")
    print(f"Fake features: {fake_features.shape}")
    input_dim = real_features.shape[1]

    # Create datasets
    train_dataset = SimLBRDataset(real_features, fake_features, alpha_max=alpha_max)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )

    # Model
    model = FakeImageDetector(input_dim, hidden_dim, dropout).to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters())} parameters")

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    training_history = []

    for epoch in range(max_epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for features, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epochs}"):
            features = features.to(device)
            labels = labels.float().to(device)

            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(labels)
            preds = (torch.sigmoid(logits) > 0.5).float()
            train_correct += (preds == labels).sum().item()
            train_total += len(labels)

        train_acc = train_correct / train_total
        avg_loss = train_loss / train_total

        # Validation
        val_acc = None
        if val_real_features is not None and val_fake_features is not None:
            model.eval()
            with torch.no_grad():
                val_features = np.concatenate([val_real_features, val_fake_features], axis=0)
                val_labels = np.concatenate([
                    np.zeros(len(val_real_features)),
                    np.ones(len(val_fake_features))
                ], axis=0)
                val_features_t = torch.from_numpy(val_features).float().to(device)
                val_labels_t = torch.from_numpy(val_labels).float().to(device)

                val_logits = model(val_features_t)
                val_preds = (torch.sigmoid(val_logits) > 0.5).float()
                val_acc = (val_preds == val_labels_t).float().mean().item()

        entry = {
            "epoch": epoch + 1,
            "train_loss": avg_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
        }
        training_history.append(entry)
        val_text = f"{val_acc:.4f}" if val_acc is not None else "N/A"
        print(
            f"Epoch {epoch+1}: loss={avg_loss:.4f}, "
            f"train_acc={train_acc:.4f}, val_acc={val_text}"
        )

        # Early stopping based on validation accuracy
        if val_acc is not None:
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch + 1
                patience_counter = 0
                # Save best model
                torch.save(model.state_dict(), os.path.join(output_path, "best_model.pt"))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

    # Save final model and training history
    if best_epoch == 0 or not os.path.exists(os.path.join(output_path, "best_model.pt")):
        torch.save(model.state_dict(), os.path.join(output_path, "best_model.pt"))

    with open(os.path.join(output_path, "training_history.json"), "w") as f:
        json.dump(training_history, f, indent=2)

    print(f"Training complete. Best val acc: {best_val_acc:.4f} at epoch {best_epoch}")
    return model, training_history


def main():
    parser = argparse.ArgumentParser(description="Train SimLBR with LBR")
    parser.add_argument("--real_features", type=str, required=True,
                        help="Path to real training features (.npy)")
    parser.add_argument("--fake_features", type=str, required=True,
                        help="Path to fake training features (.npy)")
    parser.add_argument("--val_real_features", type=str, default=None,
                        help="Path to validation real features")
    parser.add_argument("--val_fake_features", type=str, default=None,
                        help="Path to validation fake features")
    parser.add_argument("--output", type=str, default="checkpoints/simlbr",
                        help="Output directory for checkpoints")
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--batch_size", type=int, default=500)
    parser.add_argument("--max_epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha_max", type=float, default=0.8,
                        help="Upper bound for alpha sampling (paper uses 0.8)")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    real_feats = np.load(args.real_features)
    fake_feats = np.load(args.fake_features)

    val_real = np.load(args.val_real_features) if args.val_real_features else None
    val_fake = np.load(args.val_fake_features) if args.val_fake_features else None

    train_simlbr(
        real_features=real_feats,
        fake_features=fake_feats,
        val_real_features=val_real,
        val_fake_features=val_fake,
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
        alpha_max=args.alpha_max,
    )


if __name__ == "__main__":
    main()
