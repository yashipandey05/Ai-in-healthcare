# User Manual

## Patient Privacy-Preserving ML Using Synthetic Data & Federated Learning

---

## 1. Overview

This project demonstrates how **machine learning** can be applied to **healthcare data** while **preserving patient privacy** through three key techniques:

1. **Synthetic Data Generation** — Creates realistic but entirely artificial patient records, ensuring no real Protected Health Information (PHI) is used.
2. **Federated Learning** — Trains ML models across multiple simulated hospitals without ever centralizing raw patient data.
3. **Differential Privacy** — Adds mathematically calibrated noise to model updates, providing formal privacy guarantees.

---

## 2. What the Project Does

The system predicts **hospital readmission risk** (high vs. low) for patients using clinical features:

| Feature              | Description                     | Range       |
|----------------------|---------------------------------|-------------|
| age                  | Patient age                     | 18–100      |
| bmi                  | Body Mass Index                 | 15–55       |
| systolic_bp          | Systolic blood pressure         | 80–220 mmHg |
| diastolic_bp         | Diastolic blood pressure        | 50–140 mmHg |
| heart_rate           | Heart rate                      | 40–150 bpm  |
| glucose              | Blood glucose level             | 50–400 mg/dL|
| cholesterol          | Cholesterol level               | 100–400     |
| hemoglobin           | Hemoglobin level                | 6–20 g/dL   |
| creatinine           | Creatinine level                | 0.3–10 mg/dL|
| num_prev_admissions  | Number of previous admissions   | 0–15        |

**Target**: `readmission` — Binary (0 = Low Risk, 1 = High Risk)

---

## 3. How to Run

### Quick Start (Windows)
1. Double-click `run.bat`
2. Wait 3–5 minutes
3. View results in the `results/` folder

### Manual Execution
```bash
cd patient_privacy_fl
pip install -r requirements.txt
python main.py
```

### Interactive Notebook
```bash
jupyter notebook demo_notebook.ipynb
```

---

## 4. Understanding the Experiment Pipeline

The experiment runs 9 automated steps:

| Step | Name                          | Description                                        |
|------|-------------------------------|----------------------------------------------------|
| 1    | Synthetic Data Generation     | Creates 5,000 artificial patient records            |
| 2    | Hospital Partitioning         | Splits data across 5 simulated hospitals (non-IID)  |
| 3    | Centralized Baseline          | Trains one model on ALL data (no privacy)           |
| 4    | Federated Learning (No DP)    | Trains collaboratively without sharing data         |
| 5    | Federated Learning + DP       | Same as Step 4 with differential privacy            |
| 6    | Local-Only Models             | Each hospital trains independently                  |
| 7    | Privacy Analysis              | Measures privacy metrics (DCR, MIA, attribute risk) |
| 8    | Privacy-Utility Tradeoff      | Tests different privacy budgets (epsilon values)    |
| 9    | Final Comparison              | Generates plots, tables, and saves results          |

---

## 5. Understanding the Output

### 5.1 Console Output
The program prints progress for each step and a final comparison table:

```
Model                          Accuracy    AUC        F1
--------------------------------------------------------------
Centralized (No Privacy)        0.7360    0.7813    0.6012
Federated (No DP)               0.7450    0.8027    0.6256
Federated + DP (epsilon=1.0)    0.6720    0.7408    0.4777
Local-Only (Average)            0.6600    0.7006    0.5418
```

### 5.2 Output Files

| File | What It Shows |
|------|---------------|
| `results/training_comparison.png` | Side-by-side accuracy, AUC, and loss curves |
| `results/privacy_utility_tradeoff.png` | How accuracy drops as privacy increases |
| `results/data_distribution.png` | How data is distributed across hospitals |
| `results/experiment_results.json` | All numerical results in machine-readable format |

### 5.3 Interpreting Results

- **Higher Accuracy/AUC** = Better model performance
- **Lower Epsilon (ε)** = Stronger privacy guarantee
- **Federated ≈ Centralized** = FL successfully collaborates without sharing data
- **MIA Advantage ≈ 0** = Model does not memorize training data (good privacy)
- **High DCR** = Synthetic data is far from real records (good privacy)

---

## 6. Customizing Parameters

Edit `config.py` to change:

```python
NUM_PATIENTS = 5000      # More patients → better model, slower training
NUM_HOSPITALS = 5        # More hospitals → more federated, less data per node
NUM_ROUNDS = 30          # More rounds → better convergence
DP_EPSILON = 1.0         # Lower → more private, less accurate
DP_NOISE_MULTIPLIER = 0.5  # Higher → more noise, more private
```

---

## 7. Key Concepts Explained

### Federated Learning (FedAvg)
Instead of sending patient data to a central server, each hospital:
1. Downloads the current global model
2. Trains it on local data
3. Sends only the **model weights** (not data) back
4. The server averages all weights → new global model
5. Repeat for N rounds

### Differential Privacy
- **Gradient Clipping**: Limits how much any single patient can influence the model
- **Gaussian Noise**: Adds random noise to gradients proportional to sensitivity
- **Privacy Budget (ε)**: Total "information leakage" allowed; ε=1.0 is strong privacy

### Synthetic Data
- Generated using realistic statistical distributions (normal, log-normal, Poisson)
- Mimics real clinical ranges but contains **zero real patient records**
- Privacy verified using Distance to Closest Record (DCR) metric

---

## 8. FAQ

**Q: Does this use real patient data?**
A: No. All data is synthetically generated. No real PHI is used.

**Q: Do I need a GPU?**
A: No. The project runs on CPU. GPU acceleration is auto-detected if available.

**Q: How long does it take to run?**
A: Approximately 3–5 minutes on a standard laptop.

**Q: Can I change the number of hospitals or patients?**
A: Yes, edit `config.py` and re-run `python main.py`.

**Q: What if I get encoding errors on Windows?**
A: Run with: `$env:PYTHONIOENCODING="utf-8"; python main.py`
