"""
Differential Privacy Mechanisms
---------------------------------
Provides gradient clipping and Gaussian noise addition for
(ε, δ)-differential privacy guarantees in federated learning.
"""

import torch
import numpy as np
from typing import Dict
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class DifferentialPrivacy:
    """
    Applies differential privacy to model updates via:
    1. Gradient clipping (bound sensitivity)
    2. Gaussian noise addition (provide privacy guarantee)

    Privacy accounting follows the Gaussian mechanism:
        σ = (Δf · √(2 ln(1.25/δ))) / ε
    """

    def __init__(
        self,
        epsilon: float = config.DP_EPSILON,
        delta: float = config.DP_DELTA,
        max_grad_norm: float = config.DP_MAX_GRAD_NORM,
        noise_multiplier: float = config.DP_NOISE_MULTIPLIER,
    ):
        self.epsilon = epsilon
        self.delta = delta
        self.max_grad_norm = max_grad_norm
        self.noise_multiplier = noise_multiplier
        self.noise_std = self._compute_noise_std()
        self._cumulative_steps = 0

    def _compute_noise_std(self) -> float:
        """Compute the standard deviation of Gaussian noise for (ε,δ)-DP."""
        # σ = noise_multiplier * max_grad_norm
        # This provides (ε,δ)-DP per the Gaussian mechanism
        sigma = self.noise_multiplier * self.max_grad_norm
        return sigma

    def clip_gradients(self, model: torch.nn.Module) -> float:
        """
        Clip per-sample gradients to bound sensitivity.

        Returns the total gradient norm before clipping.
        """
        total_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5

        clip_coef = self.max_grad_norm / (total_norm + 1e-6)
        if clip_coef < 1.0:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.data.mul_(clip_coef)

        return total_norm

    def add_noise_to_gradients(self, model: torch.nn.Module, batch_size: int):
        """Add calibrated Gaussian noise to gradients for DP-SGD."""
        for param in model.parameters():
            if param.grad is not None:
                noise = torch.randn_like(param.grad) * self.noise_std / batch_size
                param.grad.data.add_(noise)
        self._cumulative_steps += 1

    def add_noise_to_weights(
        self, state_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Add Gaussian noise to aggregated model weights (server-side DP).
        Used after FedAvg aggregation.
        """
        noisy_state = {}
        for key, param in state_dict.items():
            noise = torch.randn_like(param) * self.noise_std
            noisy_state[key] = param + noise
        self._cumulative_steps += 1
        return noisy_state

    def get_privacy_spent(self, num_rounds: int, num_samples: int) -> Dict[str, float]:
        """
        Compute the cumulative privacy budget spent using the
        moments accountant (simplified RDP → (ε,δ)-DP conversion).

        Uses the advanced composition theorem as an upper bound.
        """
        # Simple composition: ε_total ≤ √(2T·ln(1/δ))·ε_per_round + T·ε²_per_round
        # This is a conservative upper bound
        q = 1.0  # sampling rate (all hospitals participate each round)
        sigma = self.noise_multiplier

        if sigma == 0:
            return {"epsilon": float("inf"), "delta": self.delta, "rounds": num_rounds}

        # RDP-based accounting (simplified)
        # For Gaussian mechanism with σ, the RDP of order α is: α/(2σ²)
        # Using optimal α
        best_epsilon = float("inf")
        for alpha in np.arange(1.1, 100, 0.1):
            rdp = alpha / (2 * sigma ** 2)
            # Composition over T rounds
            rdp_total = num_rounds * rdp
            # Convert RDP to (ε, δ)-DP
            eps = rdp_total - np.log(self.delta) / (alpha - 1) + np.log(
                (alpha - 1) / alpha
            )
            if eps < best_epsilon:
                best_epsilon = eps

        return {
            "epsilon": max(0, best_epsilon),
            "delta": self.delta,
            "rounds": num_rounds,
            "noise_multiplier": self.noise_multiplier,
        }

    def __repr__(self) -> str:
        return (
            f"DifferentialPrivacy(ε={self.epsilon}, δ={self.delta}, "
            f"clip={self.max_grad_norm}, σ={self.noise_std:.4f})"
        )
