"""
MLP Classifier for SimLBR fake image detection.

The classifier is a simple 2-layer MLP trained on DINOv3 features.
"""
import torch
import torch.nn as nn


class FakeImageDetector(nn.Module):
    """
    2-layer MLP for fake image detection.

    Architecture:
        Input -> Linear -> ReLU -> Dropout -> Linear -> Sigmoid
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 1024,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns logits."""
        return self.net(x).squeeze(-1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Returns binary predictions (0=real, 1=fake)."""
        with torch.no_grad():
            logits = self.forward(x)
            return (torch.sigmoid(logits) > 0.5).long()
