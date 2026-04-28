# Patient Privacy-Preserving ML Using Synthetic Data & Federated Learning

## Team Details
| Field            | Details                          |
|------------------|----------------------------------|
| Team Number      | 11                               |
| Member 1         | Yashi Pandey— Roll No:2210992563 |
| Member 2         | Savya Sharma— Roll No:2210990809 |
| Supervisor       | Dr. S.B. Goyal                   |
| Department       | Btech CSE                        |
| University       | Chitkara University Punjab       |
| Submission Date  | March 2026                       |
| Project Title    | Patient Privacy-Preserving ML    |
|                  | Using Synthetic Data & Federated |               
|                  | Learning                         |
| Type             | Research Paper                   |
| Current Status   | Accepted/Submitted               |


---

## Software / Platform Used
| Component          | Details                    |
|--------------------|----------------------------|
| Operating System   | Windows 10/11 (or Linux)   |
| IDE                | VS Code / PyCharm          |
| Language           | Python 3.10+               |
| ML Framework       | PyTorch 2.0+               |
| Data Processing    | NumPy, Pandas, SciPy       |
| Visualization      | Matplotlib, Seaborn        |
| ML Utilities       | scikit-learn               |
| Version Control    | Git                        |

---

## Programming Language
Python 3.10+ (tested on Python 3.11)

---

## Steps to Run the Code

### Prerequisites
1. Install **Python 3.10 or higher** from https://www.python.org/downloads/
2. Ensure `pip` is available (comes with Python installer)

### Installation
```bash
# Step 1: Navigate to the project folder
cd patient_privacy_fl

# Step 2: (Optional) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Step 3: Install dependencies
pip install -r requirements.txt
```

### Running the Experiment
```bash
# Run the full experiment pipeline (takes ~3-5 minutes)
python main.py
```

### Running the Interactive Notebook
```bash
# Launch the Jupyter Notebook for step-by-step walkthrough
jupyter notebook demo_notebook.ipynb
```

### Running via Batch Script (Windows)
```bash
run.bat
```

---

## Required Libraries / Tools

All dependencies are listed in `requirements.txt`:

| Library        | Version  | Purpose                                   |
|----------------|----------|-------------------------------------------|
| torch          | >= 2.0.0 | Deep learning framework (model training)  |
| numpy          | >= 1.24  | Numerical computing                       |
| pandas         | >= 2.0   | Data manipulation and analysis            |
| scikit-learn   | >= 1.3   | ML utilities, metrics, preprocessing      |
| matplotlib     | >= 3.7   | Plotting and visualization                |
| seaborn        | >= 0.12  | Statistical visualization                 |
| scipy          | >= 1.10  | Scientific computing, distributions       |
| tqdm           | >= 4.65  | Progress bars                             |

---

## Username / Password
**Not applicable** — This project does not require any login, database credentials, or API keys.

---

## Input and Expected Output

### Input
- **No external input files required.** The project generates its own synthetic patient data at runtime.
- Configurable parameters are in `config.py` (number of patients, hospitals, privacy budget, etc.)

### Expected Output
After running `python main.py`, the following outputs are generated:

| Output File                          | Description                                   |
|--------------------------------------|-----------------------------------------------|
| `results/experiment_results.json`    | All numerical metrics in JSON format          |
| `results/training_comparison.png`    | Accuracy/AUC/Loss curves for all approaches   |
| `results/privacy_utility_tradeoff.png` | Privacy budget vs model performance plot     |
| `results/data_distribution.png`      | Hospital data distribution visualization      |

### Expected Console Output (Summary)
```
Model                          Accuracy    AUC        F1
──────────────────────────────────────────────────────────
Centralized (No Privacy)        0.7360    0.7813    0.6012
Federated (No DP)               0.7450    0.8027    0.6256
Federated + DP (epsilon=1.0)    0.6720    0.7408    0.4777
Local-Only (Average)            0.6600    0.7006    0.5418
```

---

## Project Structure
```
patient_privacy_fl/
├── README_SUBMISSION.md         # This file (submission README)
├── README.md                    # Technical README
├── requirements.txt             # Python dependencies
├── config.py                    # All hyperparameters & configuration
├── main.py                      # Main entry point — run full experiment
├── run.bat                      # One-click Windows run script
├── demo_notebook.ipynb          # Interactive Jupyter Notebook demo
│
├── data/
│   └── synthetic_generator.py   # Synthetic patient data generation
├── models/
│   ├── local_model.py           # Neural network model (PyTorch)
│   └── federated_server.py      # Federated averaging server
├── privacy/
│   ├── differential_privacy.py  # DP-SGD & Gaussian mechanism
│   └── privacy_metrics.py       # Privacy evaluation metrics
├── training/
│   ├── local_trainer.py         # Per-hospital training logic
│   └── federated_trainer.py     # Federated learning orchestrator
├── evaluation/
│   └── evaluator.py             # Evaluation, plots, comparison
├── utils/
│   └── helpers.py               # Preprocessing & utility functions
│
├── results/                     # Generated output (after running)
│   ├── experiment_results.json
│   ├── training_comparison.png
│   ├── privacy_utility_tradeoff.png
│   └── data_distribution.png
│
├── dataset/
│   └── sample_synthetic_data.csv  # Pre-generated sample dataset
│
├── screenshots/                 # Output proof screenshots
│   └── (generated after running screenshot script)
│
└── docs/
    ├── INSTALLATION_GUIDE.md    # Detailed installation guide
    ├── USER_MANUAL.md           # User manual
    └── Project_Report.md        # Project report
```
