"""
Utility functions for data preprocessing and common operations.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import List, Tuple
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def preprocess_dataframe(
    df: pd.DataFrame, target_col: str = "readmission"
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Preprocess a patient dataframe: separate features/target, scale features.

    Returns (X_scaled, y, scaler)
    """
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].values.astype(np.float32)
    y = df[target_col].values.astype(np.float32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    return X_scaled, y, scaler


def split_test_set(
    X: np.ndarray, y: np.ndarray, test_size: float = config.TEST_SPLIT,
    seed: int = config.RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train and test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return X_train, X_test, y_train, y_test


def prepare_hospital_data(
    hospital_dfs: List[pd.DataFrame],
    scaler: StandardScaler,
    target_col: str = "readmission",
    val_fraction: float = config.VAL_SPLIT,
    seed: int = config.RANDOM_SEED,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Prepare data for each hospital: scale features, split into train/val.

    Returns (hospital_train_data, hospital_val_data)
    """
    train_data = []
    val_data = []

    for df in hospital_dfs:
        feature_cols = [c for c in df.columns if c != target_col]
        X = scaler.transform(df[feature_cols].values.astype(np.float32)).astype(np.float32)
        y = df[target_col].values.astype(np.float32)

        if val_fraction > 0 and len(X) > 20:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y, test_size=val_fraction, random_state=seed
            )
            train_data.append((X_tr, y_tr))
            val_data.append((X_val, y_val))
        else:
            train_data.append((X, y))
            val_data.append((None, None))

    return train_data, val_data


def set_seed(seed: int = config.RANDOM_SEED):
    """Set random seeds for reproducibility."""
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
