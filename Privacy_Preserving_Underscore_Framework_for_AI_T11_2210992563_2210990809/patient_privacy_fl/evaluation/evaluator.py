"""
Evaluator
----------
Comprehensive evaluation of centralized, local-only, and federated models.
Generates comparison tables, plots, and privacy analysis.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, precision_score,
    recall_score, classification_report, confusion_matrix, roc_curve
)
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def evaluate_model(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
) -> Dict[str, float]:
    """Evaluate a model and return comprehensive metrics."""
    model.eval()
    device = next(model.parameters()).device

    with torch.no_grad():
        X_t = torch.FloatTensor(X_test).to(device)
        logits = model(X_t)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs > 0.5).astype(int)

    y = y_test.astype(int)

    metrics = {
        "model_name": model_name,
        "accuracy": accuracy_score(y, preds),
        "auc": roc_auc_score(y, probs) if len(np.unique(y)) > 1 else 0.5,
        "f1": f1_score(y, preds, zero_division=0),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
    }
    return metrics


def train_centralized_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 50,
) -> tuple:
    """Train a centralized model (baseline, no privacy) for comparison."""
    from models.local_model import create_model

    model = create_model(input_dim=X_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    dataset = TensorDataset(
        torch.FloatTensor(X_train), torch.FloatTensor(y_train)
    )
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)

    history = []
    print(f"\n  Training Centralized Model ({epochs} epochs)...")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(config.DEVICE), y_batch.to(config.DEVICE)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = loss_fn(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            metrics = evaluate_model(model, X_test, y_test, "Centralized")
            history.append(metrics)
            print(f"    Epoch {epoch+1:3d} | Loss: {total_loss/len(loader):.4f} | "
                  f"Acc: {metrics['accuracy']:.4f} | AUC: {metrics['auc']:.4f}")

    return model, history


def plot_training_comparison(
    federated_metrics: List[Dict],
    federated_dp_metrics: Optional[List[Dict]],
    centralized_metrics: Dict[str, float],
    save_path: str = "results/training_comparison.png",
):
    """Plot training curves comparing all approaches."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Extract federated metrics
    rounds = [m["round"] for m in federated_metrics]
    fl_acc = [m["global"]["accuracy"] for m in federated_metrics]
    fl_auc = [m["global"]["auc"] for m in federated_metrics]
    fl_loss = [m["global"]["loss"] for m in federated_metrics]

    # Plot 1: Accuracy
    axes[0].plot(rounds, fl_acc, "b-o", markersize=3, label="Federated (No DP)")
    if federated_dp_metrics:
        fl_dp_acc = [m["global"]["accuracy"] for m in federated_dp_metrics]
        axes[0].plot(rounds, fl_dp_acc, "r-s", markersize=3, label="Federated + DP")
    axes[0].axhline(y=centralized_metrics["accuracy"], color="g", linestyle="--",
                     label=f"Centralized ({centralized_metrics['accuracy']:.3f})")
    axes[0].set_xlabel("Communication Round")
    axes[0].set_ylabel("Test Accuracy")
    axes[0].set_title("Accuracy Comparison")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: AUC
    axes[1].plot(rounds, fl_auc, "b-o", markersize=3, label="Federated (No DP)")
    if federated_dp_metrics:
        fl_dp_auc = [m["global"]["auc"] for m in federated_dp_metrics]
        axes[1].plot(rounds, fl_dp_auc, "r-s", markersize=3, label="Federated + DP")
    axes[1].axhline(y=centralized_metrics["auc"], color="g", linestyle="--",
                     label=f"Centralized ({centralized_metrics['auc']:.3f})")
    axes[1].set_xlabel("Communication Round")
    axes[1].set_ylabel("AUC-ROC")
    axes[1].set_title("AUC-ROC Comparison")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Plot 3: Loss
    axes[2].plot(rounds, fl_loss, "b-o", markersize=3, label="Federated (No DP)")
    if federated_dp_metrics:
        fl_dp_loss = [m["global"]["loss"] for m in federated_dp_metrics]
        axes[2].plot(rounds, fl_dp_loss, "r-s", markersize=3, label="Federated + DP")
    axes[2].set_xlabel("Communication Round")
    axes[2].set_ylabel("Test Loss")
    axes[2].set_title("Loss Comparison")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("Centralized vs Federated vs Federated+DP", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot saved] {save_path}")


def plot_privacy_utility_tradeoff(
    results: List[Dict[str, float]],
    save_path: str = "results/privacy_utility_tradeoff.png",
):
    """Plot the privacy-utility tradeoff curve."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    epsilons = [r["epsilon"] for r in results]
    accuracies = [r["accuracy"] for r in results]
    aucs = [r["auc"] for r in results]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.plot(epsilons, accuracies, "bo-", label="Accuracy", markersize=6)
    ax1.plot(epsilons, aucs, "rs-", label="AUC", markersize=6)
    ax1.set_xlabel("Privacy Budget (ε) — lower = more private", fontsize=12)
    ax1.set_ylabel("Model Performance", fontsize=12)
    ax1.set_title("Privacy-Utility Tradeoff", fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.invert_xaxis()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot saved] {save_path}")


def plot_hospital_data_distribution(
    hospital_data: list,
    save_path: str = "results/data_distribution.png",
):
    """Visualise the data distribution across hospitals."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    n_hospitals = len(hospital_data)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Sample sizes
    sizes = [len(X) for X, _ in hospital_data]
    colors = sns.color_palette("husl", n_hospitals)
    axes[0].bar(range(n_hospitals), sizes, color=colors)
    axes[0].set_xlabel("Hospital ID")
    axes[0].set_ylabel("Number of Patients")
    axes[0].set_title("Data Distribution Across Hospitals")
    axes[0].set_xticks(range(n_hospitals))

    # Label distribution
    pos_rates = [y.mean() for _, y in hospital_data]
    axes[1].bar(range(n_hospitals), pos_rates, color=colors)
    axes[1].set_xlabel("Hospital ID")
    axes[1].set_ylabel("Positive Rate (Readmission)")
    axes[1].set_title("Label Distribution (Non-IID)")
    axes[1].set_xticks(range(n_hospitals))
    axes[1].axhline(y=np.mean(pos_rates), color="red", linestyle="--",
                     label=f"Mean: {np.mean(pos_rates):.2%}")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot saved] {save_path}")


def print_results_table(results: Dict[str, Dict[str, float]]):
    """Print a formatted comparison table."""
    print(f"\n{'='*75}")
    print(f"  {'Model':<30} {'Accuracy':>10} {'AUC':>10} {'F1':>10} {'Precision':>10} {'Recall':>10}")
    print(f"  {'-'*70}")
    for name, m in results.items():
        print(f"  {name:<30} {m['accuracy']:>10.4f} {m['auc']:>10.4f} "
              f"{m['f1']:>10.4f} {m['precision']:>10.4f} {m['recall']:>10.4f}")
    print(f"{'='*75}\n")
