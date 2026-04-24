"""
Federated Aggregation Server
------------------------------
Implements Federated Averaging (FedAvg) and secure aggregation logic.
The server never sees raw patient data – only model weight updates.
"""

import torch
import copy
from typing import List, Dict, Optional
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.local_model import PatientRiskModel, create_model


class FederatedServer:
    """
    Central aggregation server for federated learning.

    Responsibilities:
    - Maintain the global model
    - Distribute global weights to hospitals
    - Aggregate local model updates (FedAvg)
    - Optionally add DP noise to aggregated updates
    """

    def __init__(self, input_dim: int = config.NUM_FEATURES):
        self.global_model = create_model(input_dim)
        self.round_num = 0
        self.history: List[Dict[str, float]] = []

    def get_global_weights(self) -> Dict[str, torch.Tensor]:
        """Return a copy of the global model's state dict."""
        return copy.deepcopy(self.global_model.state_dict())

    def aggregate_weights(
        self,
        local_weights_list: List[Dict[str, torch.Tensor]],
        sample_counts: List[int],
        dp_noise_fn=None,
    ) -> Dict[str, torch.Tensor]:
        """
        Federated Averaging: weighted average of local model updates.

        Parameters
        ----------
        local_weights_list : list of state dicts from each hospital
        sample_counts : number of training samples at each hospital
        dp_noise_fn : optional function to add DP noise to aggregated weights

        Returns
        -------
        Updated global state dict.
        """
        total_samples = sum(sample_counts)
        weights_fractions = [n / total_samples for n in sample_counts]

        # Weighted average of each parameter
        avg_state = {}
        for key in local_weights_list[0].keys():
            avg_state[key] = torch.zeros_like(local_weights_list[0][key], dtype=torch.float32)
            for i, local_w in enumerate(local_weights_list):
                avg_state[key] += weights_fractions[i] * local_w[key].float()

        # Add differential privacy noise if provided
        if dp_noise_fn is not None:
            avg_state = dp_noise_fn(avg_state)

        # Update global model
        self.global_model.load_state_dict(avg_state)
        self.round_num += 1

        return avg_state

    def evaluate_global_model(
        self,
        test_loader: torch.utils.data.DataLoader,
    ) -> Dict[str, float]:
        """Evaluate the global model on a held-out test set."""
        self.global_model.eval()
        correct = 0
        total = 0
        all_probs = []
        all_labels = []
        loss_fn = torch.nn.BCEWithLogitsLoss()
        total_loss = 0.0

        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(config.DEVICE)
                y_batch = y_batch.to(config.DEVICE).float()
                logits = self.global_model(X_batch)
                loss = loss_fn(logits, y_batch)
                total_loss += loss.item() * len(y_batch)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).long()
                correct += (preds == y_batch.long()).sum().item()
                total += len(y_batch)
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(y_batch.cpu().numpy())

        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / total if total > 0 else 0.0

        # AUC
        from sklearn.metrics import roc_auc_score
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except ValueError:
            auc = 0.5

        metrics = {
            "accuracy": accuracy,
            "loss": avg_loss,
            "auc": auc,
            "round": self.round_num,
        }
        self.history.append(metrics)
        return metrics
