"""
Privacy Metrics
----------------
Quantitative measures to evaluate the privacy properties of
synthetic data and federated learning outputs.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from typing import Dict, Tuple
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def nearest_neighbour_distance_ratio(
    synthetic: np.ndarray, real: np.ndarray
) -> Dict[str, float]:
    """
    Compute the Distance to Closest Record (DCR) metric.

    For each synthetic record, find the nearest real record.
    High DCR values indicate good privacy (synthetic ≠ real).

    Returns min, mean, and median DCR.
    """
    # Normalise both datasets
    combined = np.vstack([synthetic, real])
    mu, sigma = combined.mean(axis=0), combined.std(axis=0) + 1e-8
    syn_norm = (synthetic - mu) / sigma
    real_norm = (real - mu) / sigma

    # Pairwise distances
    dists = cdist(syn_norm, real_norm, metric="euclidean")
    min_dists = dists.min(axis=1)

    return {
        "dcr_min": float(min_dists.min()),
        "dcr_mean": float(min_dists.mean()),
        "dcr_median": float(np.median(min_dists)),
        "dcr_5th_percentile": float(np.percentile(min_dists, 5)),
    }


def membership_inference_risk(
    model,
    train_data: np.ndarray,
    test_data: np.ndarray,
    train_labels: np.ndarray,
    test_labels: np.ndarray,
) -> Dict[str, float]:
    """
    Estimate membership inference attack (MIA) risk.

    A model that overfits will have significantly lower loss on training
    data than test data. The gap indicates vulnerability.

    Returns the loss gap and estimated MIA advantage.
    """
    import torch

    model.eval()
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")

    with torch.no_grad():
        # Training set loss
        X_tr = torch.FloatTensor(train_data).to(next(model.parameters()).device)
        y_tr = torch.FloatTensor(train_labels).to(next(model.parameters()).device)
        train_losses = loss_fn(model(X_tr), y_tr).cpu().numpy()

        # Test set loss
        X_te = torch.FloatTensor(test_data).to(next(model.parameters()).device)
        y_te = torch.FloatTensor(test_labels).to(next(model.parameters()).device)
        test_losses = loss_fn(model(X_te), y_te).cpu().numpy()

    train_mean_loss = float(train_losses.mean())
    test_mean_loss = float(test_losses.mean())
    loss_gap = test_mean_loss - train_mean_loss

    # Simple threshold-based MIA: predict "member" if loss < threshold
    threshold = np.median(np.concatenate([train_losses, test_losses]))
    tp = (train_losses < threshold).sum()  # correctly identified members
    fp = (test_losses < threshold).sum()   # incorrectly identified as members
    tpr = tp / len(train_losses)
    fpr = fp / len(test_losses)
    mia_advantage = tpr - fpr

    return {
        "train_loss": train_mean_loss,
        "test_loss": test_mean_loss,
        "loss_gap": loss_gap,
        "mia_tpr": float(tpr),
        "mia_fpr": float(fpr),
        "mia_advantage": float(mia_advantage),
    }


def attribute_inference_risk(
    synthetic_df: pd.DataFrame,
    real_df: pd.DataFrame,
    sensitive_columns: list,
) -> Dict[str, float]:
    """
    Estimate attribute inference risk by checking how accurately
    sensitive attributes can be inferred from other attributes
    using the synthetic data as a proxy.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import cross_val_score

    risks = {}
    non_sensitive = [c for c in synthetic_df.columns if c not in sensitive_columns]

    for col in sensitive_columns:
        if col not in synthetic_df.columns:
            continue

        # Discretize continuous sensitive attributes
        if synthetic_df[col].dtype in [np.float64, np.float32]:
            bins = pd.qcut(synthetic_df[col], q=4, labels=False, duplicates="drop")
            target_syn = bins.values
            bins_real = pd.qcut(real_df[col], q=4, labels=False, duplicates="drop")
            target_real = bins_real.values
        else:
            le = LabelEncoder()
            target_syn = le.fit_transform(synthetic_df[col])
            target_real = le.transform(real_df[col])

        X_syn = synthetic_df[non_sensitive].select_dtypes(include=[np.number]).values

        # Train on synthetic, evaluate correlation
        clf = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=5)
        scores = cross_val_score(clf, X_syn, target_syn, cv=3, scoring="accuracy")
        risks[f"attr_inference_{col}"] = float(scores.mean())

    return risks


def compute_all_privacy_metrics(
    synthetic_df: pd.DataFrame,
    real_df: pd.DataFrame,
    model=None,
    train_data=None,
    test_data=None,
    train_labels=None,
    test_labels=None,
) -> Dict[str, float]:
    """Compute all privacy metrics and return a consolidated dictionary."""
    feature_cols = [c for c in real_df.columns if c != "readmission"]

    metrics = {}

    # DCR metric
    dcr = nearest_neighbour_distance_ratio(
        synthetic_df[feature_cols].values,
        real_df[feature_cols].values,
    )
    metrics.update(dcr)

    # MIA risk (if model provided)
    if model is not None and train_data is not None:
        mia = membership_inference_risk(
            model, train_data, test_data, train_labels, test_labels
        )
        metrics.update(mia)

    # Attribute inference risk
    attr = attribute_inference_risk(
        synthetic_df, real_df, sensitive_columns=["age", "glucose"]
    )
    metrics.update(attr)

    return metrics
