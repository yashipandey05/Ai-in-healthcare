"""
Global configuration for the Patient Privacy Federated Learning project.
"""

import torch

# ──────────────────────────────────────────────
# Data Generation
# ──────────────────────────────────────────────
NUM_PATIENTS = 5000           # Total synthetic patients to generate
NUM_FEATURES = 10             # Clinical features per patient
POSITIVE_RATE = 0.30          # Fraction of high-risk (readmission) patients
RANDOM_SEED = 42

# ──────────────────────────────────────────────
# Federated Learning
# ──────────────────────────────────────────────
NUM_HOSPITALS = 5             # Simulated hospital nodes
NUM_ROUNDS = 30               # Federated communication rounds
LOCAL_EPOCHS = 3              # Local training epochs per round
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NON_IID = True                # Whether to create non-IID data splits

# ──────────────────────────────────────────────
# Differential Privacy
# ──────────────────────────────────────────────
ENABLE_DP = True              # Enable differential privacy
DP_EPSILON = 1.0              # Privacy budget (lower = more private)
DP_DELTA = 1e-5               # Delta parameter for (ε,δ)-DP
DP_MAX_GRAD_NORM = 1.0        # Gradient clipping bound
DP_NOISE_MULTIPLIER = 0.5     # Gaussian noise multiplier

# ──────────────────────────────────────────────
# Model Architecture
# ──────────────────────────────────────────────
HIDDEN_DIM_1 = 64
HIDDEN_DIM_2 = 32
DROPOUT_RATE = 0.3

# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────
TEST_SPLIT = 0.2              # Fraction held out for global test
VAL_SPLIT = 0.1               # Fraction for validation

# ──────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
