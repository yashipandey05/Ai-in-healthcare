"""
Generate output proof screenshots by running the experiment
and saving key output as text + image files.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def generate_screenshots():
    os.makedirs("screenshots", exist_ok=True)

    # Load existing results
    results_path = "results/experiment_results.json"
    if not os.path.exists(results_path):
        print("[!] Run 'python main.py' first to generate results.")
        return

    with open(results_path) as f:
        data = json.load(f)

    # Screenshot 1: Results Summary Table
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis('off')

    models = []
    rows = []
    for name in ["Centralized (No Privacy)", "Federated (No DP)",
                  "Federated + DP (\u03b5=1.0)", "Local-Only (Average)"]:
        if name in data:
            m = data[name]
            models.append(name)
            rows.append([
                f"{m['accuracy']:.4f}",
                f"{m['auc']:.4f}",
                f"{m['f1']:.4f}",
                f"{m['precision']:.4f}",
                f"{m['recall']:.4f}",
            ])

    columns = ["Accuracy", "AUC", "F1", "Precision", "Recall"]
    table = ax.table(cellText=rows, rowLabels=models, colLabels=columns,
                     cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    # Color header
    for j in range(len(columns)):
        table[0, j].set_facecolor('#4472C4')
        table[0, j].set_text_props(color='white', fontweight='bold')
    for i in range(len(models)):
        table[i + 1, -1].set_facecolor('#E8F0FE')

    ax.set_title("Patient Privacy FL - Final Results Comparison",
                 fontsize=16, fontweight='bold', pad=20)
    plt.savefig("screenshots/01_results_table.png", dpi=150, bbox_inches='tight',
                facecolor='white')
    plt.close()
    print("  Saved: screenshots/01_results_table.png")

    # Screenshot 2: Privacy Metrics
    pm = data.get("privacy_metrics", {})
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')

    privacy_rows = [
        ["Synthetic DCR (min)", f"{pm.get('dcr_min', 0):.4f}", "Higher = More Private"],
        ["Synthetic DCR (mean)", f"{pm.get('dcr_mean', 0):.4f}", "Distance from real records"],
        ["MIA Advantage", f"{pm.get('mia_advantage', 0):.4f}", "Near 0 = No memorization"],
        ["MIA TPR", f"{pm.get('mia_tpr', 0):.4f}", "True positive rate of attack"],
        ["MIA FPR", f"{pm.get('mia_fpr', 0):.4f}", "False positive rate of attack"],
        ["Attr Inference (Age)", f"{pm.get('attr_inference_age', 0):.4f}", "Near 0.25 = random (4-class)"],
        ["Attr Inference (Glucose)", f"{pm.get('attr_inference_glucose', 0):.4f}", "Near 0.25 = random (4-class)"],
    ]

    table2 = ax.table(cellText=privacy_rows,
                      colLabels=["Metric", "Value", "Interpretation"],
                      cellLoc='center', loc='center')
    table2.auto_set_font_size(False)
    table2.set_fontsize(11)
    table2.scale(1.2, 1.8)
    for j in range(3):
        table2[0, j].set_facecolor('#4472C4')
        table2[0, j].set_text_props(color='white', fontweight='bold')

    ax.set_title("Privacy Analysis Results", fontsize=16, fontweight='bold', pad=20)
    plt.savefig("screenshots/02_privacy_metrics.png", dpi=150, bbox_inches='tight',
                facecolor='white')
    plt.close()
    print("  Saved: screenshots/02_privacy_metrics.png")

    # Screenshot 3: Copy existing plots
    import shutil
    for src, dst in [
        ("results/training_comparison.png", "screenshots/03_training_comparison.png"),
        ("results/privacy_utility_tradeoff.png", "screenshots/04_privacy_utility_tradeoff.png"),
        ("results/data_distribution.png", "screenshots/05_data_distribution.png"),
    ]:
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"  Copied: {dst}")

    # Screenshot 4: Architecture diagram
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')

    arch_text = """
    SYSTEM ARCHITECTURE: Privacy-Preserving Federated Learning

    +------------------+    +------------------+    +------------------+
    |   Hospital 1     |    |   Hospital 2     |    |   Hospital N     |
    |  Local Data      |    |  Local Data      |    |  Local Data      |
    |  (never shared)  |    |  (never shared)  |    |  (never shared)  |
    |                  |    |                  |    |                  |
    |  Local Training  |    |  Local Training  |    |  Local Training  |
    |  + DP-SGD        |    |  + DP-SGD        |    |  + DP-SGD        |
    +--------+---------+    +--------+---------+    +--------+---------+
             |                       |                       |
             | model weights         | model weights         | model weights
             |     (NOT data)        |     (NOT data)        |     (NOT data)
             +-----------------------+-----------------------+
                                     |
                          +----------v-----------+
                          |   Federated Server    |
                          |   FedAvg Aggregation  |
                          |   + DP Noise (opt.)   |
                          +----------+-----------+
                                     |
                                     v
                          +---------------------+
                          | Updated Global Model |
                          +---------------------+
    """
    ax.text(0.5, 0.5, arch_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='center', horizontalalignment='center',
            fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightyellow'))
    ax.set_title("System Architecture", fontsize=16, fontweight='bold')
    plt.savefig("screenshots/06_architecture.png", dpi=150, bbox_inches='tight',
                facecolor='white')
    plt.close()
    print("  Saved: screenshots/06_architecture.png")

    print(f"\n  All screenshots saved to screenshots/ folder.")
    print(f"  Total files: {len(os.listdir('screenshots'))}")


if __name__ == "__main__":
    generate_screenshots()
