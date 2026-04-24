"""
Package the project into a submission-ready ZIP file.

Usage:
    python package_submission.py

Generates: PatientPrivacyFL_T00_XXXXXXX_XXXXXXX.zip
"""

import os
import sys
import zipfile
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Configuration (EDIT THESE) ──────────────────────────
PROJECT_TITLE = "PatientPrivacyFL"
TEAM_NUMBER = "T00"
ROLL_NUMBERS = ["XXXXXXX", "XXXXXXX"]  # Replace with actual roll numbers
# ─────────────────────────────────────────────────────────

ZIP_NAME = f"{PROJECT_TITLE}_{TEAM_NUMBER}_{'_'.join(ROLL_NUMBERS)}.zip"

# Files/folders to include
INCLUDE = [
    "README.md",
    "README_SUBMISSION.md",
    "requirements.txt",
    "config.py",
    "main.py",
    "run.bat",
    "run.sh",
    "demo_notebook.ipynb",
    "generate_screenshots.py",
    "package_submission.py",
    "data/",
    "models/",
    "privacy/",
    "training/",
    "evaluation/",
    "utils/",
    "results/",
    "dataset/",
    "screenshots/",
    "docs/",
]

# Exclude patterns
EXCLUDE = ["__pycache__", ".pyc", ".git", "venv", "run_log.txt"]


def should_exclude(path: str) -> bool:
    for pattern in EXCLUDE:
        if pattern in path:
            return True
    return False


def package():
    root = Path(os.path.dirname(os.path.abspath(__file__)))
    zip_path = root / ZIP_NAME

    print("=" * 60)
    print("  Packaging Submission ZIP")
    print("=" * 60)
    print(f"  Output: {ZIP_NAME}")
    print()

    file_count = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in INCLUDE:
            full_path = root / item
            if full_path.is_file():
                if not should_exclude(str(full_path)):
                    arcname = f"{PROJECT_TITLE}/{item}"
                    zf.write(full_path, arcname)
                    print(f"  + {arcname}")
                    file_count += 1
            elif full_path.is_dir():
                for dirpath, dirnames, filenames in os.walk(full_path):
                    for fn in filenames:
                        fpath = Path(dirpath) / fn
                        rel = fpath.relative_to(root)
                        if not should_exclude(str(rel)):
                            arcname = f"{PROJECT_TITLE}/{rel}"
                            zf.write(fpath, arcname)
                            print(f"  + {arcname}")
                            file_count += 1
            else:
                print(f"  [skip] {item} (not found)")

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print()
    print("=" * 60)
    print(f"  ZIP created: {ZIP_NAME}")
    print(f"  Files: {file_count}")
    print(f"  Size: {size_mb:.2f} MB")
    print("=" * 60)

    # Validate
    print("\n  Validating submission...")
    validate_zip(zip_path)


def validate_zip(zip_path):
    """Check that all required submission components are present."""
    required = {
        "Source Code (main.py)": False,
        "README file": False,
        "requirements.txt": False,
        "Dataset sample": False,
        "Run file (run.bat)": False,
        "Notebook demo": False,
        "Output screenshots": False,
        "Project Report": False,
        "Installation Guide": False,
        "User Manual": False,
    }

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        for n in names:
            nl = n.lower()
            if "main.py" in nl:
                required["Source Code (main.py)"] = True
            if "readme" in nl:
                required["README file"] = True
            if "requirements.txt" in nl:
                required["requirements.txt"] = True
            if "dataset" in nl or ".csv" in nl:
                required["Dataset sample"] = True
            if "run.bat" in nl or "run.sh" in nl:
                required["Run file (run.bat)"] = True
            if ".ipynb" in nl:
                required["Notebook demo"] = True
            if "screenshot" in nl or ".png" in nl:
                required["Output screenshots"] = True
            if "report" in nl:
                required["Project Report"] = True
            if "installation" in nl:
                required["Installation Guide"] = True
            if "user_manual" in nl or "manual" in nl:
                required["User Manual"] = True

    all_pass = True
    for item, present in required.items():
        status = "PASS" if present else "FAIL"
        icon = "+" if present else "X"
        if not present:
            all_pass = False
        print(f"  [{icon}] {item}: {status}")

    print()
    if all_pass:
        print("  ALL CHECKS PASSED - Submission is complete!")
    else:
        print("  WARNING: Some items are missing. Please check above.")


if __name__ == "__main__":
    package()
