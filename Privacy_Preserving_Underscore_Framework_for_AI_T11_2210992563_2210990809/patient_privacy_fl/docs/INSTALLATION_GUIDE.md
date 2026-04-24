# Installation Guide

## Patient Privacy-Preserving ML Using Synthetic Data & Federated Learning

---

## System Requirements

| Requirement       | Minimum                | Recommended            |
|-------------------|------------------------|------------------------|
| OS                | Windows 10 / Ubuntu 20 | Windows 11 / Ubuntu 22 |
| Python            | 3.10                   | 3.11                   |
| RAM               | 4 GB                   | 8 GB+                  |
| Disk Space        | 2 GB                   | 5 GB                   |
| GPU               | Not required           | NVIDIA CUDA (optional) |

---

## Step-by-Step Installation

### Step 1: Install Python

**Windows:**
1. Download Python 3.11+ from https://www.python.org/downloads/
2. Run the installer
3. **IMPORTANT**: Check the box "Add Python to PATH" during installation
4. Verify installation:
   ```cmd
   python --version
   ```

**Linux/Mac:**
```bash
sudo apt update && sudo apt install python3 python3-pip python3-venv
```

### Step 2: Download / Extract the Project

1. Extract the ZIP file to a folder on your desktop
2. Open a terminal/command prompt
3. Navigate to the project folder:
   ```cmd
   cd path\to\patient_privacy_fl
   ```

### Step 3: Create Virtual Environment (Recommended)

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `torch` — PyTorch deep learning framework
- `numpy` — Numerical computing
- `pandas` — Data manipulation
- `scikit-learn` — ML utilities and metrics
- `matplotlib` — Visualization
- `seaborn` — Statistical plots
- `scipy` — Scientific computing
- `tqdm` — Progress bars

### Step 5: Verify Installation

```bash
python -c "import torch; import numpy; import pandas; import sklearn; print('All dependencies OK!')"
```

---

## Running the Project

### Option A: One-Click Script
**Windows:**
```cmd
run.bat
```

**Linux/Mac:**
```bash
chmod +x run.sh
./run.sh
```

### Option B: Command Line
```bash
python main.py
```

### Option C: Jupyter Notebook
```bash
pip install jupyter
jupyter notebook demo_notebook.ipynb
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `python is not recognized` | Add Python to PATH or reinstall with PATH option checked |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `CUDA out of memory` | The project auto-detects CPU/GPU; CPU is sufficient |
| `UnicodeEncodeError` on Windows | Set environment variable: `$env:PYTHONIOENCODING="utf-8"` |
| Slow training | Reduce `NUM_ROUNDS` or `NUM_PATIENTS` in `config.py` |

---

## Configuration

All parameters can be adjusted in `config.py`:

```python
NUM_PATIENTS = 5000    # Number of synthetic patients
NUM_HOSPITALS = 5      # Simulated hospital nodes
NUM_ROUNDS = 30        # Federated communication rounds
DP_EPSILON = 1.0       # Privacy budget (lower = more private)
```
