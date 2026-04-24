"""
Local Hospital Model
---------------------
A feed-forward neural network for binary classification (readmission risk).
Designed to be lightweight so it can be trained locally at each hospital node.
"""

import torch
import torch.nn as nn
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class PatientRiskModel(nn.Module):
    """
    Multi-layer perceptron for patient readmission prediction.

    Architecture:
        Input → Linear(H1) → BN → ReLU → Dropout →
        Linear(H2) → BN → ReLU → Dropout →
        Linear(1) → Sigmoid
    """

    def __init__(
        self,
        input_dim: int = config.NUM_FEATURES,
        hidden_dim_1: int = config.HIDDEN_DIM_1,
        hidden_dim_2: int = config.HIDDEN_DIM_2,
        dropout: float = config.DROPOUT_RATE,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_1),
            nn.BatchNorm1d(hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.BatchNorm1d(hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim_2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)

    def get_flat_params(self) -> torch.Tensor:
        """Return all model parameters as a single flat vector."""
        return torch.cat([p.data.view(-1) for p in self.parameters()])

    def set_flat_params(self, flat_params: torch.Tensor):
        """Set model parameters from a flat vector."""
        offset = 0
        for p in self.parameters():
            numel = p.numel()
            p.data.copy_(flat_params[offset:offset + numel].view(p.shape))
            offset += numel

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def create_model(input_dim: int = config.NUM_FEATURES) -> PatientRiskModel:
    """Factory function to create a new model on the configured device."""
    model = PatientRiskModel(input_dim=input_dim).to(config.DEVICE)
    return model


if __name__ == "__main__":
    model = create_model()
    print(f"Model architecture:\n{model}")
    print(f"\nTotal parameters: {model.count_parameters():,}")
    # Test forward pass
    dummy = torch.randn(4, config.NUM_FEATURES).to(config.DEVICE)
    out = model(dummy)
    print(f"Output shape: {out.shape}")
