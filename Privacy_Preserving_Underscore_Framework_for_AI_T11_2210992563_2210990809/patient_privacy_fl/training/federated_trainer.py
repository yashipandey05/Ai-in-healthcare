"""
Federated Training Orchestrator
---------------------------------
Orchestrates the full federated learning process:
  1. Distribute global model to hospitals
  2. Collect locally-trained model updates
  3. Aggregate and optionally add DP noise
  4. Evaluate global model
  5. Repeat for N rounds
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.federated_server import FederatedServer
from training.local_trainer import LocalTrainer
from privacy.differential_privacy import DifferentialPrivacy


class FederatedTrainer:
    """
    End-to-end federated learning orchestrator.
    """

    def __init__(
        self,
        hospital_data: List[Tuple[np.ndarray, np.ndarray]],
        test_data: Tuple[np.ndarray, np.ndarray],
        val_splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        enable_dp: bool = config.ENABLE_DP,
    ):
        """
        Parameters
        ----------
        hospital_data : list of (X, y) tuples, one per hospital
        test_data : (X_test, y_test) for global evaluation
        val_splits : optional list of (X_val, y_val) per hospital
        enable_dp : whether to use differential privacy
        """
        self.n_hospitals = len(hospital_data)
        self.server = FederatedServer(input_dim=config.NUM_FEATURES)

        # DP engine
        self.dp_engine = DifferentialPrivacy() if enable_dp else None
        self.enable_dp = enable_dp

        # Create local trainers
        self.trainers: List[LocalTrainer] = []
        for i, (X, y) in enumerate(hospital_data):
            val_X, val_y = (val_splits[i] if val_splits else (None, None))
            trainer = LocalTrainer(
                hospital_id=i,
                train_data=X,
                train_labels=y,
                val_data=val_X,
                val_labels=val_y,
                dp_engine=self.dp_engine if enable_dp else None,
            )
            self.trainers.append(trainer)

        # Global test set
        X_test, y_test = test_data
        test_dataset = TensorDataset(
            torch.FloatTensor(X_test), torch.FloatTensor(y_test)
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=config.BATCH_SIZE, shuffle=False
        )

        # Training history
        self.round_metrics: List[Dict] = []

    def train(
        self,
        num_rounds: int = config.NUM_ROUNDS,
        local_epochs: int = config.LOCAL_EPOCHS,
        verbose: bool = True,
    ) -> List[Dict]:
        """
        Run the full federated training loop.

        Returns list of per-round metrics.
        """
        print(f"\n{'='*60}")
        print(f"  Federated Learning | {self.n_hospitals} hospitals | "
              f"{'DP enabled' if self.enable_dp else 'No DP'}")
        print(f"{'='*60}")

        pbar = tqdm(range(1, num_rounds + 1), desc="FL Rounds", disable=not verbose)

        for round_num in pbar:
            # 1. Get current global weights
            global_weights = self.server.get_global_weights()

            # 2. Local training at each hospital
            local_weights_list = []
            sample_counts = []
            round_local_metrics = []

            for trainer in self.trainers:
                updated_weights, local_metrics = trainer.train_one_round(
                    global_weights=global_weights,
                    local_epochs=local_epochs,
                )
                local_weights_list.append(updated_weights)
                sample_counts.append(trainer.n_samples)
                round_local_metrics.append(local_metrics)

            # 3. Aggregate with optional DP noise
            dp_fn = self.dp_engine.add_noise_to_weights if self.enable_dp else None
            self.server.aggregate_weights(
                local_weights_list, sample_counts, dp_noise_fn=dp_fn
            )

            # 4. Evaluate global model
            global_metrics = self.server.evaluate_global_model(self.test_loader)

            # Record metrics
            round_result = {
                "round": round_num,
                "global": global_metrics,
                "local": round_local_metrics,
            }
            self.round_metrics.append(round_result)

            # Update progress bar
            pbar.set_postfix({
                "acc": f"{global_metrics['accuracy']:.3f}",
                "auc": f"{global_metrics['auc']:.3f}",
                "loss": f"{global_metrics['loss']:.3f}",
            })

        # Privacy budget spent
        if self.enable_dp:
            total_samples = sum(t.n_samples for t in self.trainers)
            privacy_spent = self.dp_engine.get_privacy_spent(
                num_rounds=num_rounds, num_samples=total_samples
            )
            print(f"\n  Privacy budget spent: ε = {privacy_spent['epsilon']:.2f}, "
                  f"δ = {privacy_spent['delta']}")

        final = self.round_metrics[-1]["global"]
        print(f"\n  Final Global Model → Acc: {final['accuracy']:.4f} | "
              f"AUC: {final['auc']:.4f} | Loss: {final['loss']:.4f}")

        return self.round_metrics

    def get_global_model(self):
        """Return the trained global model."""
        return self.server.global_model
