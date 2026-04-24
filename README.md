# Privacy-Preserving Framework for AI — Team 11

A privacy-preserving machine learning framework for healthcare that combines **Synthetic Data Generation**, **Federated Learning**, and **Differential Privacy** to train models on patient data without compromising privacy.

## Problem Statement

Predict whether a patient is at high risk for hospital readmission using synthetic clinical features (age, BMI, blood pressure, glucose, etc.) — all while ensuring no real patient data is exposed.

## Key Features

- Synthetic patient data generation (no real PHI used)
- Federated Learning across simulated hospital nodes (FedAvg)
- Differential Privacy with configurable epsilon budget
- Comparison of centralized, local-only, federated, and federated+DP models
- Evaluation on accuracy, AUC, and privacy metrics

## Project Structure

```
pro/
├── README.md
├── Team_11_Source_Code.zip
├── Team_11_Research_Paper.docx
├── Team_11_Project_Report.docx
│
└── Privacy_Preserving_Underscore_Framework_for_AI_T11_.../
    ├── Demo_Video.mp4
    ├── Updated Research Paper - Abstract.pdf
    │
    └── patient_privacy_fl/          # Main source code
        ├── main.py                  # Entry point — run all experiments
        ├── config.py                # Global configuration & hyperparameters
        ├── requirements.txt         # Python dependencies
        ├── run.sh / run.bat         # Quick-run scripts (Linux/Windows)
        ├── demo_notebook.ipynb      # Interactive Jupyter demo
        │
        ├── data/
        │   └── synthetic_generator.py   # Generates synthetic patient records
        │
        ├── models/
        │   ├── local_model.py           # PyTorch local hospital model
        │   └── federated_server.py      # Federated aggregation server
        │
        ├── privacy/
        │   ├── differential_privacy.py  # DP noise mechanisms
        │   └── privacy_metrics.py       # Privacy evaluation metrics
        │
        ├── training/
        │   ├── local_trainer.py         # Per-node training logic
        │   └── federated_trainer.py     # Federated training orchestrator
        │
        ├── evaluation/
        │   └── evaluator.py             # Model evaluation & comparison
        │
        ├── utils/
        │   └── helpers.py               # Utility functions
        │
        ├── dataset/                     # Generated data & DB
        │   ├── full_synthetic_patients.csv
        │   ├── sample_synthetic_data.csv
        │   ├── patient_privacy_fl.db
        │   ├── data_dictionary.json
        │   └── hospital_splits/         # Per-hospital data partitions
        │
        ├── results/                     # Experiment outputs & plots
        ├── screenshots/                 # Result screenshots
        └── docs/
            ├── INSTALLATION_GUIDE.md
            ├── USER_MANUAL.md
            └── Project_Report.md
```

## Tech Stack

- Python 3.10+
- PyTorch
- NumPy, Pandas, Scikit-learn
- Matplotlib, Seaborn
- SciPy, tqdm

## Setup & Run

```bash
cd Privacy_Preserving_Underscore_Framework_for_AI_T11_2210992563_2210990809/patient_privacy_fl

# Install dependencies
pip install -r requirements.txt

# Run experiments
python main.py
```

Or use the provided scripts:
```bash
# Linux/macOS
./run.sh

# Windows
run.bat
```

## Configuration

All hyperparameters are in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| NUM_PATIENTS | 5000 | Total synthetic patients |
| NUM_HOSPITALS | 5 | Simulated hospital nodes |
| NUM_ROUNDS | 30 | Federated communication rounds |
| DP_EPSILON | 1.0 | Privacy budget (lower = more private) |
| NON_IID | True | Non-IID data partitioning |

## Results

The framework compares four training approaches:
1. **Centralized** — trained on all data (upper bound, privacy-violating)
2. **Local-Only** — each hospital trains independently
3. **Federated** — collaborative training without data sharing
4. **Federated + DP** — federated learning with differential privacy guarantees

Output plots and metrics are saved to `results/`.

## References

- McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data" (2017)
- Abadi et al., "Deep Learning with Differential Privacy" (2016)
- Rieke et al., "The Future of Digital Health with Federated Learning" (2020)

## Team

- Yashi Pandey — Chitkara University Institute of Engineering & Technology, Rajpura, Punjab
- Savya Sharma — Chitkara University Institute of Engineering & Technology, Rajpura, Punjab
