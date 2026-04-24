# Patient Privacy-Preserving ML with Synthetic Data & Federated Learning

## Overview

This project demonstrates privacy-preserving machine learning for healthcare, combining:

- **Synthetic Data Generation**: Creating realistic but artificial patient records using SDV (Synthetic Data Vault) and statistical methods, ensuring no real patient data is exposed.
- **Federated Learning**: Training ML models across multiple simulated hospital nodes without centralizing raw data.
- **Differential Privacy**: Adding calibrated noise to model updates to provide formal privacy guarantees.

## Project Structure

```
patient_privacy_fl/
├── README.md
├── requirements.txt
├── config.py                    # Global configuration
├── data/
│   └── synthetic_generator.py   # Synthetic patient data generation
├── models/
│   ├── local_model.py           # Local hospital model (PyTorch)
│   └── federated_server.py      # Federated aggregation server
├── privacy/
│   ├── differential_privacy.py  # Differential privacy mechanisms
│   └── privacy_metrics.py       # Privacy evaluation metrics
├── training/
│   ├── local_trainer.py         # Per-node training logic
│   └── federated_trainer.py     # Federated training orchestrator
├── evaluation/
│   └── evaluator.py             # Model evaluation & comparison
├── utils/
│   └── helpers.py               # Utility functions
└── main.py                      # Entry point – run experiments
```

## Task

**Binary classification**: Predict whether a patient is at high risk for hospital readmission based on synthetic clinical features (age, BMI, blood pressure, glucose, etc.).

## How It Works

1. **Synthetic Data Generation**: Generates realistic patient records with configurable distributions. No real PHI (Protected Health Information) is used.
2. **Data Partitioning**: Data is split across N simulated hospital nodes (non-IID partitioning supported).
3. **Local Training**: Each hospital trains a local model on its private data.
4. **Federated Aggregation**: Model weights are aggregated using Federated Averaging (FedAvg) with optional differential privacy noise.
5. **Evaluation**: Compare centralized, local-only, and federated models on accuracy, AUC, and privacy metrics.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Key Results

The experiment compares:
- **Centralized Model**: Trained on all data (upper bound, but privacy-violating)
- **Local-Only Models**: Each hospital trains independently (no collaboration)
- **Federated Model**: Collaborative training without data sharing
- **Federated + DP Model**: Federated learning with differential privacy guarantees

## References

- McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data" (2017)
- Abadi et al., "Deep Learning with Differential Privacy" (2016)
- Rieke et al., "The Future of Digital Health with Federated Learning" (2020)
