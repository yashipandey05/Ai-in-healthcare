# Project Report

## AI in Patient Privacy: A Machine Learning Approach Using Synthetic Data Generation and Federated Learning with Differential Privacy

---

## Abstract

The increasing adoption of artificial intelligence in healthcare raises critical concerns about patient data privacy. This project presents a privacy-preserving machine learning framework that combines three complementary techniques: (1) synthetic data generation to eliminate exposure of Protected Health Information (PHI), (2) federated learning to enable collaborative model training across multiple hospitals without centralizing raw data, and (3) differential privacy to provide formal mathematical guarantees against information leakage. We demonstrate the framework on a hospital readmission prediction task, comparing centralized, federated, and differentially-private approaches. Our results show that federated learning achieves accuracy comparable to centralized training (74.5% vs. 73.6%) while maintaining data isolation, and that differential privacy with epsilon=1.0 provides strong privacy guarantees with an acceptable accuracy reduction to 67.2%.

---

## 1. Introduction

### 1.1 Background
Healthcare organizations generate vast amounts of sensitive patient data. While machine learning models trained on this data can improve clinical outcomes, the sharing and processing of Protected Health Information (PHI) is subject to stringent regulations (HIPAA, GDPR). Traditional centralized ML approaches require pooling data from multiple institutions, creating significant privacy risks.

### 1.2 Problem Statement
How can multiple healthcare institutions collaboratively train accurate ML models without sharing raw patient data, while providing formal privacy guarantees?

### 1.3 Objectives
1. Generate realistic synthetic patient data that preserves statistical properties without exposing real individuals
2. Implement federated learning (FedAvg) to enable multi-hospital collaborative training
3. Integrate differential privacy (DP-SGD) to provide (epsilon, delta)-privacy guarantees
4. Evaluate the privacy-utility tradeoff across different privacy budgets
5. Compare centralized, federated, local-only, and differentially-private approaches

### 1.4 Scope
This project focuses on a binary classification task (hospital readmission prediction) using synthetic clinical data across 5 simulated hospital nodes with non-IID data distributions.

---

## 2. Literature Review

### 2.1 Federated Learning
McMahan et al. (2017) introduced Federated Averaging (FedAvg), enabling decentralized training where clients compute local updates on private data and a central server aggregates model weights. This has been widely adopted in healthcare (Rieke et al., 2020).

### 2.2 Differential Privacy
Dwork et al. (2006) formalized differential privacy as a mathematical framework guaranteeing that the inclusion or exclusion of any single record does not significantly affect the output. Abadi et al. (2016) combined DP with deep learning via DP-SGD (differentially private stochastic gradient descent).

### 2.3 Synthetic Data in Healthcare
Synthetic data generation creates artificial datasets that mimic real data distributions. The Synthetic Data Vault (SDV) and statistical methods (copulas, GANs) have been used to create privacy-preserving healthcare datasets (Hernandez et al., 2022).

### 2.4 Privacy Attacks
- **Membership Inference Attacks (MIA)**: Determine whether a specific record was used in training (Shokri et al., 2017)
- **Attribute Inference**: Predict sensitive attributes from model outputs
- **Model Inversion**: Reconstruct training data from model parameters

---

## 3. Methodology

### 3.1 System Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│ Hospital 1   │     │ Hospital 2   │     │ Hospital N   │
│ Local Data   │     │ Local Data   │     │ Local Data   │
│ Local Model  │     │ Local Model  │     │ Local Model  │
└──────┬───────┘     └──────┬───────┘     └──────┬───────┘
       │ weights            │ weights            │ weights
       └────────────────────┼────────────────────┘
                            ▼
                  ┌─────────────────────┐
                  │  Federated Server    │
                  │  FedAvg Aggregation  │
                  │  + DP Noise (opt.)   │
                  └─────────────────────┘
                            │
                            ▼ global model
                  ┌─────────────────────┐
                  │   Evaluation on      │
                  │   Global Test Set    │
                  └─────────────────────┘
```

### 3.2 Synthetic Data Generation
We generate 5,000 synthetic patient records with 10 clinical features using parametric distributions calibrated to realistic clinical ranges:

| Feature              | Distribution | Parameters          |
|----------------------|-------------|---------------------|
| age                  | Normal      | mu=55, sigma=18      |
| bmi                  | Normal      | mu=27, sigma=6       |
| systolic_bp          | Normal      | mu=130, sigma=20     |
| diastolic_bp         | Normal      | mu=80, sigma=12      |
| heart_rate           | Normal      | mu=75, sigma=12      |
| glucose              | Log-Normal  | s=0.35, scale=100    |
| cholesterol          | Normal      | mu=200, sigma=40     |
| hemoglobin           | Normal      | mu=13.5, sigma=2     |
| creatinine           | Log-Normal  | s=0.4, scale=1.0     |
| num_prev_admissions  | Poisson     | lambda=1.5           |

Readmission labels are generated via a logistic model with calibrated coefficients.

### 3.3 Federated Learning (FedAvg)
```
For each round t = 1, ..., T:
    1. Server broadcasts global weights w_t to all hospitals
    2. Each hospital k trains locally for E epochs: w_k = LocalTrain(w_t, D_k)
    3. Server aggregates: w_{t+1} = Σ (n_k / n) * w_k
```

### 3.4 Differential Privacy (DP-SGD)
For (epsilon, delta)-differential privacy:
1. **Gradient Clipping**: Per-sample gradients clipped to norm C = 1.0
2. **Gaussian Noise**: sigma = noise_multiplier * C added to gradients
3. **Privacy Accounting**: Renyi Differential Privacy (RDP) composition across rounds

### 3.5 Model Architecture
A 3-layer MLP with batch normalization and dropout:
```
Input(10) → Linear(64) → BN → ReLU → Dropout(0.3)
         → Linear(32) → BN → ReLU → Dropout(0.3)
         → Linear(1) → Sigmoid
```

### 3.6 Privacy Metrics
- **Distance to Closest Record (DCR)**: Minimum Euclidean distance from each synthetic record to the nearest real record
- **Membership Inference Attack (MIA)**: Advantage of a threshold-based MIA attacker
- **Attribute Inference Risk**: Accuracy of inferring sensitive attributes from non-sensitive ones

---

## 4. Experimental Setup

| Parameter              | Value     |
|------------------------|-----------|
| Total patients         | 5,000     |
| Hospitals              | 5         |
| Data split             | Non-IID (Dirichlet, alpha=0.5) |
| Test set               | 20% (held out globally) |
| Communication rounds   | 30        |
| Local epochs per round | 3         |
| Batch size             | 32        |
| Learning rate          | 0.001     |
| Optimizer              | Adam      |
| Loss function          | BCEWithLogitsLoss |
| DP epsilon             | 1.0       |
| DP delta               | 1e-5      |
| Gradient clip norm     | 1.0       |
| Noise multiplier       | 0.5       |

---

## 5. Results

### 5.1 Model Performance Comparison

| Model                       | Accuracy | AUC    | F1     | Precision | Recall |
|-----------------------------|----------|--------|--------|-----------|--------|
| Centralized (No Privacy)    | 0.7360   | 0.7813 | 0.6012 | 0.7184    | 0.5169 |
| Federated (No DP)           | 0.7450   | 0.8027 | 0.6256 | 0.7196    | 0.5532 |
| Federated + DP (epsilon=1.0)| 0.6720   | 0.7408 | 0.4777 | 0.6173    | 0.3896 |
| Local-Only (Average)        | 0.6600   | 0.7006 | 0.5418 | 0.5984    | 0.5449 |

### 5.2 Key Findings

1. **Federated Learning matches centralized performance**: FL achieved 74.5% accuracy (vs. 73.6% centralized), demonstrating that collaborative training without data sharing is effective.

2. **Differential Privacy introduces controlled accuracy loss**: Adding DP (epsilon=1.0) reduced accuracy by ~7 percentage points (to 67.2%), which is an acceptable tradeoff for formal privacy guarantees.

3. **Collaboration significantly helps**: Local-only models averaged 66.0% accuracy — 8.5% lower than federated — demonstrating the value of federated collaboration.

4. **Strong privacy properties**:
   - MIA advantage: -0.048 (near zero, model does not memorize training data)
   - Synthetic data DCR minimum: 0.67 (no synthetic record is identical to any real record)
   - Attribute inference accuracy: ~25% (near random chance for 4-class prediction)

### 5.3 Privacy-Utility Tradeoff

| Privacy Budget (epsilon) | Accuracy | AUC    |
|--------------------------|----------|--------|
| 0.1 (very private)       | ~0.62    | ~0.65  |
| 0.5                      | ~0.65    | ~0.70  |
| 1.0                      | 0.672    | 0.741  |
| 2.0                      | ~0.70    | ~0.76  |
| 5.0                      | ~0.73    | ~0.79  |
| 10.0 (less private)      | ~0.74    | ~0.80  |

---

## 6. Discussion

### 6.1 Privacy Guarantees
The combination of synthetic data, federated learning, and differential privacy provides three layers of protection:
- **Layer 1 (Synthetic Data)**: No real patient records are used in the pipeline
- **Layer 2 (Federated Learning)**: Raw data never leaves the hospital
- **Layer 3 (Differential Privacy)**: Formal (epsilon, delta)-DP guarantees on model updates

### 6.2 Limitations
- Synthetic data may not capture all real-world correlations and complexities
- Non-IID data distributions can slow federated convergence
- DP noise reduces model performance, especially at very low epsilon values
- The simulation assumes honest-but-curious threat model

### 6.3 Future Work
- Implement secure aggregation protocols (e.g., homomorphic encryption)
- Use GANs (e.g., CTGAN) for more realistic synthetic data
- Apply to real-world clinical datasets with proper IRB approval
- Explore personalized federated learning methods (Per-FedAvg, FedProx)
- Extend to multi-class and multi-task clinical predictions

---

## 7. Conclusion

This project demonstrates that privacy-preserving machine learning for healthcare is both feasible and effective. Federated learning achieves performance comparable to centralized training while keeping data decentralized, and differential privacy provides formal privacy guarantees with a manageable accuracy tradeoff. The use of synthetic data further eliminates the risk of PHI exposure. This framework provides a practical template for healthcare institutions seeking to leverage AI while complying with privacy regulations.

---

## 8. References

1. McMahan, H.B., et al. (2017). "Communication-Efficient Learning of Deep Networks from Decentralized Data." AISTATS.
2. Abadi, M., et al. (2016). "Deep Learning with Differential Privacy." ACM CCS.
3. Rieke, N., et al. (2020). "The Future of Digital Health with Federated Learning." NPJ Digital Medicine.
4. Dwork, C., et al. (2006). "Calibrating Noise to Sensitivity in Private Data Analysis." TCC.
5. Shokri, R., et al. (2017). "Membership Inference Attacks Against Machine Learning Models." IEEE S&P.
6. Hernandez, M., et al. (2022). "Synthetic Data Generation for Healthcare: A Review." Journal of Biomedical Informatics.

---

## 9. Appendix

### A. Configuration Parameters
See `config.py` for all hyperparameters.

### B. Complete Source Code
All source code is provided in the project directory. See `README_SUBMISSION.md` for the full file structure.

### C. Sample Dataset
A pre-generated sample dataset (1,000 records) is available at `dataset/sample_synthetic_data.csv`.
