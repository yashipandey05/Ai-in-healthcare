"""
Synthetic Patient Data Generator
---------------------------------
Generates realistic but entirely artificial patient records for
privacy-preserving ML research. No real PHI is used.

Features generated:
  - age, bmi, systolic_bp, diastolic_bp, heart_rate
  - glucose, cholesterol, hemoglobin, creatinine, num_prev_admissions
  - target: readmission risk (0 = low, 1 = high)
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Tuple, Dict
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ── Feature distributions (based on realistic clinical ranges) ────────

FEATURE_SPECS: Dict[str, dict] = {
    "age":                {"dist": "normal",  "params": {"loc": 55, "scale": 18}, "clip": (18, 100)},
    "bmi":                {"dist": "normal",  "params": {"loc": 27, "scale": 6},  "clip": (15, 55)},
    "systolic_bp":        {"dist": "normal",  "params": {"loc": 130, "scale": 20}, "clip": (80, 220)},
    "diastolic_bp":       {"dist": "normal",  "params": {"loc": 80,  "scale": 12}, "clip": (50, 140)},
    "heart_rate":         {"dist": "normal",  "params": {"loc": 75,  "scale": 12}, "clip": (40, 150)},
    "glucose":            {"dist": "lognorm", "params": {"s": 0.35, "scale": 100}, "clip": (50, 400)},
    "cholesterol":        {"dist": "normal",  "params": {"loc": 200, "scale": 40}, "clip": (100, 400)},
    "hemoglobin":         {"dist": "normal",  "params": {"loc": 13.5, "scale": 2}, "clip": (6, 20)},
    "creatinine":         {"dist": "lognorm", "params": {"s": 0.4, "scale": 1.0},  "clip": (0.3, 10)},
    "num_prev_admissions": {"dist": "poisson", "params": {"mu": 1.5},              "clip": (0, 15)},
}


def _sample_feature(name: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a single feature from its specification."""
    spec = FEATURE_SPECS[name]
    dist_name = spec["dist"]
    params = spec["params"]
    lo, hi = spec["clip"]

    if dist_name == "normal":
        values = rng.normal(params["loc"], params["scale"], size=n)
    elif dist_name == "lognorm":
        values = rng.lognormal(
            mean=np.log(params["scale"]), sigma=params["s"], size=n
        )
    elif dist_name == "poisson":
        values = rng.poisson(params["mu"], size=n).astype(float)
    else:
        raise ValueError(f"Unknown distribution: {dist_name}")

    return np.clip(values, lo, hi)


def _generate_labels(df: pd.DataFrame, positive_rate: float,
                     rng: np.random.Generator) -> np.ndarray:
    """
    Generate readmission risk labels using a logistic model on features,
    calibrated so that ~positive_rate fraction are positive.
    """
    # Standardise features
    X = df.values.copy()
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    # Coefficients – higher age, BMI, glucose, prev admissions → higher risk
    coefs = np.array([0.6, 0.4, 0.3, 0.2, 0.1, 0.5, 0.2, -0.3, 0.3, 0.7])
    logits = X @ coefs

    # Shift logits so that the expected positive rate matches target
    threshold = np.quantile(logits, 1 - positive_rate)
    probs = 1 / (1 + np.exp(-(logits - threshold)))

    labels = (rng.random(len(df)) < probs).astype(int)
    return labels


def generate_synthetic_data(
    n_patients: int = config.NUM_PATIENTS,
    seed: int = config.RANDOM_SEED,
    positive_rate: float = config.POSITIVE_RATE,
) -> pd.DataFrame:
    """
    Generate a complete synthetic patient dataset.

    Returns
    -------
    pd.DataFrame with clinical features + 'readmission' target column.
    """
    rng = np.random.default_rng(seed)
    data = {}
    for feat_name in FEATURE_SPECS:
        data[feat_name] = _sample_feature(feat_name, n_patients, rng)

    df = pd.DataFrame(data)
    df["readmission"] = _generate_labels(df, positive_rate, rng)

    print(f"[SyntheticGen] Generated {len(df)} patients | "
          f"Positive rate: {df['readmission'].mean():.2%}")
    return df


def partition_data_across_hospitals(
    df: pd.DataFrame,
    n_hospitals: int = config.NUM_HOSPITALS,
    non_iid: bool = config.NON_IID,
    seed: int = config.RANDOM_SEED,
) -> List[pd.DataFrame]:
    """
    Partition data across simulated hospital nodes.

    Parameters
    ----------
    non_iid : bool
        If True, each hospital gets a skewed distribution (e.g., different
        age demographics) to simulate real-world heterogeneity.

    Returns
    -------
    List of DataFrames, one per hospital.
    """
    rng = np.random.default_rng(seed)

    if non_iid:
        # Sort by age and create uneven splits → each hospital serves
        # a different age demographic
        df_sorted = df.sort_values("age").reset_index(drop=True)
        # Create Dirichlet-distributed split sizes
        proportions = rng.dirichlet(np.ones(n_hospitals) * 0.5)
        proportions = (proportions * len(df)).astype(int)
        # Adjust so total matches
        proportions[-1] = len(df) - proportions[:-1].sum()

        splits = []
        idx = 0
        for size in proportions:
            splits.append(df_sorted.iloc[idx:idx + size].reset_index(drop=True))
            idx += size
    else:
        # IID random split
        indices = rng.permutation(len(df))
        chunk_size = len(df) // n_hospitals
        splits = []
        for i in range(n_hospitals):
            start = i * chunk_size
            end = start + chunk_size if i < n_hospitals - 1 else len(df)
            splits.append(df.iloc[indices[start:end]].reset_index(drop=True))

    for i, split in enumerate(splits):
        pos_rate = split["readmission"].mean()
        print(f"  Hospital {i}: {len(split)} patients | Positive rate: {pos_rate:.2%}")

    return splits


# ── Quick test ────────────────────────────────
if __name__ == "__main__":
    df = generate_synthetic_data()
    print(f"\nDataset shape: {df.shape}")
    print(df.describe().round(2))
    print("\nPartitioning across hospitals (non-IID):")
    splits = partition_data_across_hospitals(df)
