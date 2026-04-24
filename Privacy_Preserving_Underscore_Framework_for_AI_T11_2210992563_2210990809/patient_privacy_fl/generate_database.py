"""
Generate all sample databases for submission.
Creates:
  1. Full synthetic dataset (5000 patients) — CSV
  2. Per-hospital split datasets (5 CSVs) — simulating real-world FL
  3. SQLite database with all tables
  4. Data dictionary / schema documentation
  5. Dataset statistics summary
"""

import os
import sys
import sqlite3
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.synthetic_generator import generate_synthetic_data, partition_data_across_hospitals

DB_DIR = "dataset"
os.makedirs(DB_DIR, exist_ok=True)


def main():
    print("=" * 60)
    print("  Generating Sample Databases")
    print("=" * 60)

    # ── 1. Full Synthetic Dataset (CSV) ──────────────────────
    print("\n[1/5] Full synthetic dataset (5000 patients)...")
    full_df = generate_synthetic_data(n_patients=5000, seed=42)
    full_df.insert(0, "patient_id", [f"PAT-{i:05d}" for i in range(len(full_df))])
    full_df.to_csv(f"{DB_DIR}/full_synthetic_patients.csv", index=False)
    print(f"  Saved: {DB_DIR}/full_synthetic_patients.csv ({len(full_df)} records)")

    # Also keep the smaller 1000-record sample
    sample_df = full_df.sample(1000, random_state=42).reset_index(drop=True)
    sample_df.to_csv(f"{DB_DIR}/sample_synthetic_data.csv", index=False)
    print(f"  Saved: {DB_DIR}/sample_synthetic_data.csv (1000 records)")

    # ── 2. Hospital-wise Split (Non-IID CSVs) ────────────────
    print("\n[2/5] Hospital-wise split datasets (Non-IID)...")
    hospital_dfs = partition_data_across_hospitals(
        full_df.drop(columns=["patient_id"]),
        n_hospitals=5,
        non_iid=True,
        seed=42,
    )
    os.makedirs(f"{DB_DIR}/hospital_splits", exist_ok=True)
    for i, h_df in enumerate(hospital_dfs):
        h_df.insert(0, "patient_id", [f"H{i}-{j:04d}" for j in range(len(h_df))])
        h_df.insert(1, "hospital_id", i)
        fname = f"{DB_DIR}/hospital_splits/hospital_{i}_data.csv"
        h_df.to_csv(fname, index=False)
        print(f"  Saved: {fname} ({len(h_df)} patients, "
              f"readmission rate: {h_df['readmission'].mean():.2%})")

    # ── 3. SQLite Database ────────────────────────────────────
    print("\n[3/5] SQLite database...")
    db_path = f"{DB_DIR}/patient_privacy_fl.db"
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Table 1: patients (full dataset)
    cursor.execute("DROP TABLE IF EXISTS patients")
    cursor.execute("""
        CREATE TABLE patients (
            patient_id TEXT PRIMARY KEY,
            age REAL NOT NULL,
            bmi REAL NOT NULL,
            systolic_bp REAL NOT NULL,
            diastolic_bp REAL NOT NULL,
            heart_rate REAL NOT NULL,
            glucose REAL NOT NULL,
            cholesterol REAL NOT NULL,
            hemoglobin REAL NOT NULL,
            creatinine REAL NOT NULL,
            num_prev_admissions INTEGER NOT NULL,
            readmission INTEGER NOT NULL CHECK(readmission IN (0, 1))
        )
    """)
    full_df.to_sql("patients", conn, if_exists="replace", index=False)
    print(f"  Table 'patients': {len(full_df)} records")

    # Table 2: hospitals
    cursor.execute("DROP TABLE IF EXISTS hospitals")
    cursor.execute("""
        CREATE TABLE hospitals (
            hospital_id INTEGER PRIMARY KEY,
            hospital_name TEXT NOT NULL,
            location TEXT NOT NULL,
            num_patients INTEGER NOT NULL,
            readmission_rate REAL NOT NULL
        )
    """)
    hospital_info = [
        (0, "City General Hospital", "Urban - Downtown", len(hospital_dfs[0]),
         hospital_dfs[0]["readmission"].mean()),
        (1, "Suburban Medical Center", "Suburban - North", len(hospital_dfs[1]),
         hospital_dfs[1]["readmission"].mean()),
        (2, "Regional Health Clinic", "Rural - East", len(hospital_dfs[2]),
         hospital_dfs[2]["readmission"].mean()),
        (3, "University Teaching Hospital", "Urban - Campus", len(hospital_dfs[3]),
         hospital_dfs[3]["readmission"].mean()),
        (4, "Community Care Center", "Suburban - West", len(hospital_dfs[4]),
         hospital_dfs[4]["readmission"].mean()),
    ]
    cursor.executemany(
        "INSERT INTO hospitals VALUES (?, ?, ?, ?, ?)", hospital_info
    )
    print(f"  Table 'hospitals': {len(hospital_info)} records")

    # Table 3: hospital_patients (mapping)
    cursor.execute("DROP TABLE IF EXISTS hospital_patients")
    cursor.execute("""
        CREATE TABLE hospital_patients (
            patient_id TEXT NOT NULL,
            hospital_id INTEGER NOT NULL,
            age REAL, bmi REAL, systolic_bp REAL, diastolic_bp REAL,
            heart_rate REAL, glucose REAL, cholesterol REAL,
            hemoglobin REAL, creatinine REAL, num_prev_admissions INTEGER,
            readmission INTEGER,
            FOREIGN KEY (hospital_id) REFERENCES hospitals(hospital_id)
        )
    """)
    total_hp = 0
    for i, h_df in enumerate(hospital_dfs):
        hp_df = h_df.copy()
        hp_df.insert(0, "patient_id", [f"H{i}-{j:04d}" for j in range(len(hp_df))])
        hp_df.insert(1, "hospital_id", i)
        hp_df.to_sql("hospital_patients", conn, if_exists="append", index=False)
        total_hp += len(hp_df)
    print(f"  Table 'hospital_patients': {total_hp} records")

    # Table 4: experiment_results
    cursor.execute("DROP TABLE IF EXISTS experiment_results")
    cursor.execute("""
        CREATE TABLE experiment_results (
            model_name TEXT PRIMARY KEY,
            accuracy REAL,
            auc REAL,
            f1_score REAL,
            precision_val REAL,
            recall REAL
        )
    """)
    results_path = "results/experiment_results.json"
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)
        for name, m in results.items():
            if name != "privacy_metrics" and isinstance(m, dict) and "accuracy" in m:
                cursor.execute(
                    "INSERT INTO experiment_results VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("accuracy"), m.get("auc"), m.get("f1"),
                     m.get("precision"), m.get("recall")),
                )
        print(f"  Table 'experiment_results': results loaded")

    # Table 5: privacy_metrics
    cursor.execute("DROP TABLE IF EXISTS privacy_metrics")
    cursor.execute("""
        CREATE TABLE privacy_metrics (
            metric_name TEXT PRIMARY KEY,
            metric_value REAL,
            description TEXT
        )
    """)
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)
        pm = results.get("privacy_metrics", {})
        descriptions = {
            "dcr_min": "Minimum distance from synthetic to nearest real record (higher=more private)",
            "dcr_mean": "Average distance from synthetic to nearest real record",
            "dcr_median": "Median distance from synthetic to nearest real record",
            "dcr_5th_percentile": "5th percentile of DCR distribution",
            "train_loss": "Average loss on training set",
            "test_loss": "Average loss on test set",
            "loss_gap": "Gap between test and train loss (overfitting indicator)",
            "mia_tpr": "Membership Inference Attack true positive rate",
            "mia_fpr": "Membership Inference Attack false positive rate",
            "mia_advantage": "MIA advantage (near 0 = good privacy)",
            "attr_inference_age": "Attribute inference risk for age (near 0.25 = random)",
            "attr_inference_glucose": "Attribute inference risk for glucose (near 0.25 = random)",
        }
        for k, v in pm.items():
            cursor.execute(
                "INSERT INTO privacy_metrics VALUES (?, ?, ?)",
                (k, v, descriptions.get(k, "")),
            )
        print(f"  Table 'privacy_metrics': {len(pm)} records")

    conn.commit()
    conn.close()
    print(f"  Saved: {db_path}")

    # ── 4. Data Dictionary ────────────────────────────────────
    print("\n[4/5] Data dictionary...")
    data_dict = {
        "dataset_name": "Synthetic Patient Data for Privacy-Preserving FL",
        "total_records": len(full_df),
        "num_features": 10,
        "target_variable": "readmission",
        "data_source": "Synthetically generated (no real PHI)",
        "features": [
            {"name": "patient_id", "type": "string", "description": "Unique patient identifier",
             "range": "PAT-00000 to PAT-04999", "unit": "N/A"},
            {"name": "age", "type": "float", "description": "Patient age in years",
             "range": "18 - 100", "unit": "years",
             "distribution": "Normal(mean=55, std=18)"},
            {"name": "bmi", "type": "float", "description": "Body Mass Index",
             "range": "15 - 55", "unit": "kg/m^2",
             "distribution": "Normal(mean=27, std=6)"},
            {"name": "systolic_bp", "type": "float", "description": "Systolic blood pressure",
             "range": "80 - 220", "unit": "mmHg",
             "distribution": "Normal(mean=130, std=20)"},
            {"name": "diastolic_bp", "type": "float", "description": "Diastolic blood pressure",
             "range": "50 - 140", "unit": "mmHg",
             "distribution": "Normal(mean=80, std=12)"},
            {"name": "heart_rate", "type": "float", "description": "Heart rate",
             "range": "40 - 150", "unit": "bpm",
             "distribution": "Normal(mean=75, std=12)"},
            {"name": "glucose", "type": "float", "description": "Blood glucose level",
             "range": "50 - 400", "unit": "mg/dL",
             "distribution": "LogNormal(s=0.35, scale=100)"},
            {"name": "cholesterol", "type": "float", "description": "Cholesterol level",
             "range": "100 - 400", "unit": "mg/dL",
             "distribution": "Normal(mean=200, std=40)"},
            {"name": "hemoglobin", "type": "float", "description": "Hemoglobin level",
             "range": "6 - 20", "unit": "g/dL",
             "distribution": "Normal(mean=13.5, std=2)"},
            {"name": "creatinine", "type": "float", "description": "Creatinine level",
             "range": "0.3 - 10", "unit": "mg/dL",
             "distribution": "LogNormal(s=0.4, scale=1.0)"},
            {"name": "num_prev_admissions", "type": "integer",
             "description": "Number of previous hospital admissions",
             "range": "0 - 15", "unit": "count",
             "distribution": "Poisson(lambda=1.5)"},
            {"name": "readmission", "type": "integer",
             "description": "Target: Hospital readmission risk (0=Low, 1=High)",
             "range": "0 or 1", "unit": "binary",
             "distribution": "~30% positive rate"},
        ],
        "database_tables": {
            "patients": "Full synthetic patient dataset (5000 records)",
            "hospitals": "Simulated hospital metadata (5 hospitals)",
            "hospital_patients": "Patient data partitioned by hospital (non-IID)",
            "experiment_results": "ML model performance comparison",
            "privacy_metrics": "Privacy evaluation metrics with descriptions",
        },
        "files": {
            "full_synthetic_patients.csv": "Complete dataset - 5000 patients, 12 columns",
            "sample_synthetic_data.csv": "Random sample - 1000 patients for quick testing",
            "hospital_splits/hospital_X_data.csv": "Per-hospital data (5 files, non-IID split)",
            "patient_privacy_fl.db": "SQLite database with 5 tables",
            "data_dictionary.json": "This file - schema and metadata",
            "dataset_info.txt": "Human-readable dataset documentation",
        },
    }
    with open(f"{DB_DIR}/data_dictionary.json", "w") as f:
        json.dump(data_dict, f, indent=2)
    print(f"  Saved: {DB_DIR}/data_dictionary.json")

    # ── 5. Dataset Info (human-readable) ──────────────────────
    print("\n[5/5] Dataset info text file...")

    # Compute stats
    stats_lines = []
    for col in full_df.columns:
        if col == "patient_id":
            continue
        s = full_df[col]
        if s.dtype in [np.float64, np.float32, np.int64]:
            stats_lines.append(
                f"  {col:<25} min={s.min():.2f}  max={s.max():.2f}  "
                f"mean={s.mean():.2f}  std={s.std():.2f}"
            )

    info_text = f"""
================================================================================
  DATASET DOCUMENTATION
  Patient Privacy-Preserving ML with Synthetic Data & Federated Learning
================================================================================

1. OVERVIEW
-----------
  Dataset Type     : Synthetic (artificially generated, no real patient data)
  Total Records    : {len(full_df)}
  Features         : 10 clinical features + 1 binary target
  Target Variable  : readmission (0 = Low Risk, 1 = High Risk)
  Positive Rate    : {full_df['readmission'].mean():.2%}
  Privacy          : 100% synthetic - no Protected Health Information (PHI)

2. FILES INCLUDED
-----------------
  dataset/
  |-- full_synthetic_patients.csv      5000 patients (complete dataset)
  |-- sample_synthetic_data.csv        1000 patients (random sample)
  |-- patient_privacy_fl.db            SQLite database (5 tables)
  |-- data_dictionary.json             Machine-readable schema
  |-- dataset_info.txt                 This file
  |-- hospital_splits/
      |-- hospital_0_data.csv          Hospital 0 data ({len(hospital_dfs[0])} patients)
      |-- hospital_1_data.csv          Hospital 1 data ({len(hospital_dfs[1])} patients)
      |-- hospital_2_data.csv          Hospital 2 data ({len(hospital_dfs[2])} patients)
      |-- hospital_3_data.csv          Hospital 3 data ({len(hospital_dfs[3])} patients)
      |-- hospital_4_data.csv          Hospital 4 data ({len(hospital_dfs[4])} patients)

3. FEATURE DESCRIPTIONS
-----------------------
  Feature                   Type      Unit       Range         Distribution
  -------------------------------------------------------------------------
  patient_id                string    N/A        PAT-XXXXX     Unique ID
  age                       float     years      18 - 100      Normal(55, 18)
  bmi                       float     kg/m^2     15 - 55       Normal(27, 6)
  systolic_bp               float     mmHg       80 - 220      Normal(130, 20)
  diastolic_bp              float     mmHg       50 - 140      Normal(80, 12)
  heart_rate                float     bpm        40 - 150      Normal(75, 12)
  glucose                   float     mg/dL      50 - 400      LogNormal(0.35, 100)
  cholesterol               float     mg/dL      100 - 400     Normal(200, 40)
  hemoglobin                float     g/dL       6 - 20        Normal(13.5, 2)
  creatinine                float     mg/dL      0.3 - 10      LogNormal(0.4, 1.0)
  num_prev_admissions       int       count      0 - 15        Poisson(1.5)
  readmission               int       binary     0 or 1        ~30% positive

4. COMPUTED STATISTICS
----------------------
{chr(10).join(stats_lines)}

5. DATABASE TABLES (SQLite: patient_privacy_fl.db)
--------------------------------------------------
  Table                  Records    Description
  ----------------------------------------------------------------
  patients               5000       Full synthetic patient dataset
  hospitals              5          Simulated hospital metadata
  hospital_patients      5000       Patients partitioned by hospital
  experiment_results     4          ML model performance results
  privacy_metrics        12         Privacy evaluation metrics

6. HOW TO LOAD
--------------
  Python (CSV):
    import pandas as pd
    df = pd.read_csv("dataset/full_synthetic_patients.csv")

  Python (SQLite):
    import sqlite3
    conn = sqlite3.connect("dataset/patient_privacy_fl.db")
    df = pd.read_sql("SELECT * FROM patients", conn)

  SQL queries:
    SELECT * FROM patients WHERE readmission = 1;
    SELECT hospital_id, COUNT(*), AVG(readmission) FROM hospital_patients GROUP BY hospital_id;
    SELECT * FROM experiment_results ORDER BY accuracy DESC;

7. USAGE NOTES
--------------
  - This dataset is 100% SYNTHETIC. No real patient data was used.
  - Hospital splits are NON-IID (different age demographics per hospital).
  - The readmission labels are generated via a logistic model on features.
  - Safe for educational use, research, and demonstrations.
================================================================================
"""

    with open(f"{DB_DIR}/dataset_info.txt", "w", encoding="utf-8") as f:
        f.write(info_text)
    print(f"  Saved: {DB_DIR}/dataset_info.txt")

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  DATABASE GENERATION COMPLETE")
    print("=" * 60)
    print(f"""
  Files created in dataset/:
    1. full_synthetic_patients.csv    - 5,000 patients (full dataset)
    2. sample_synthetic_data.csv      - 1,000 patients (sample)
    3. hospital_splits/ (5 CSVs)      - Per-hospital non-IID data
    4. patient_privacy_fl.db          - SQLite database (5 tables)
    5. data_dictionary.json           - Machine-readable schema
    6. dataset_info.txt               - Human-readable documentation
""")


if __name__ == "__main__":
    main()
