"""
Local Trainer
--------------
Handles model training at each hospital node.
Supports optional differential privacy (DP-SGD).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import copy
from typing import Dict, Optional, Tuple
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.local_model import PatientRiskModel, create_model
from privacy.differential_privacy import DifferentialPrivacy


class LocalTrainer:
    """
    Trains a model locally at one hospital.

    Supports:
    - Standard SGD training
    - DP-SGD (gradient clipping + noise)
    """

    def __init__(
        self,
        hospital_id: int,
        train_data: np.ndarray,
        train_labels: np.ndarray,
        val_data: Optional[np.ndarray] = None,
        val_labels: Optional[np.ndarray] = None,
        dp_engine: Optional[DifferentialPrivacy] = None,
    ):
        self.hospital_id = hospital_id
        self.dp_engine = dp_engine

        # Create data loaders
        self.train_loader = self._make_loader(train_data, train_labels, shuffle=True)
        self.val_loader = (
            self._make_loader(val_data, val_labels, shuffle=False)
            if val_data is not None
            else None
        )
        self.n_samples = len(train_data)

    @staticmethod
    def _make_loader(
        X: np.ndarray, y: np.ndarray, shuffle: bool = True
    ) -> DataLoader:
        dataset = TensorDataset(
            torch.FloatTensor(X),
            torch.FloatTensor(y),
        )
        return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=shuffle)

    def train_one_round(
        self,
        global_weights: Dict[str, torch.Tensor],
        local_epochs: int = config.LOCAL_EPOCHS,
        lr: float = config.LEARNING_RATE,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        """
        Train the local model for one federated round.

        Steps:
        1. Load global weights
        2. Train for `local_epochs` on local data
        3. Return updated weights and training metrics

        Parameters
        ----------
        global_weights : state dict from the federated server
        local_epochs : number of local training epochs
        lr : learning rate

        Returns
        -------
        (updated_state_dict, metrics_dict)
        """
        # Initialize local model with global weights
        model = create_model(input_dim=config.NUM_FEATURES)
        model.load_state_dict(global_weights)
        model.train()

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()

        epoch_losses = []
        epoch_accuracies = []

        for epoch in range(local_epochs):
            batch_losses = []
            correct = 0
            total = 0

            for X_batch, y_batch in self.train_loader:
                X_batch = X_batch.to(config.DEVICE)
                y_batch = y_batch.to(config.DEVICE)

                optimizer.zero_grad()
                logits = model(X_batch)
                loss = loss_fn(logits, y_batch)
                loss.backward()

                # Apply differential privacy if enabled
                if self.dp_engine is not None:
                    self.dp_engine.clip_gradients(model)
                    self.dp_engine.add_noise_to_gradients(model, len(X_batch))

                optimizer.step()

                batch_losses.append(loss.item())
                preds = (torch.sigmoid(logits) > 0.5).long()
                correct += (preds == y_batch.long()).sum().item()
                total += len(y_batch)

            epoch_loss = np.mean(batch_losses)
            epoch_acc = correct / total
            epoch_losses.append(epoch_loss)
            epoch_accuracies.append(epoch_acc)

        # Validation
        val_metrics = {}
        if self.val_loader is not None:
            val_metrics = self._evaluate(model)

        metrics = {
            "hospital_id": self.hospital_id,
            "train_loss": float(np.mean(epoch_losses)),
            "train_acc": float(np.mean(epoch_accuracies)),
            "n_samples": self.n_samples,
            **val_metrics,
        }

        return model.state_dict(), metrics

    def _evaluate(self, model: PatientRiskModel) -> Dict[str, float]:
        """Evaluate model on validation set."""
        model.eval()
        loss_fn = nn.BCEWithLogitsLoss()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for X_batch, y_batch in self.val_loader:
                X_batch = X_batch.to(config.DEVICE)
                y_batch = y_batch.to(config.DEVICE)
                logits = model(X_batch)
                loss = loss_fn(logits, y_batch)
                total_loss += loss.item() * len(y_batch)
                preds = (torch.sigmoid(logits) > 0.5).long()
                correct += (preds == y_batch.long()).sum().item()
                total += len(y_batch)

        model.train()
        return {
            "val_loss": total_loss / total if total > 0 else 0.0,
            "val_acc": correct / total if total > 0 else 0.0,
        }
