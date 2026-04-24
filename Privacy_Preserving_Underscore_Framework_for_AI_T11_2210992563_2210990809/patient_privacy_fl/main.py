"""
Patient Privacy-Preserving ML — Main Experiment Runner
=======================================================
Demonstrates privacy-preserving machine learning for healthcare using:
  • Synthetic patient data generation
  • Federated learning across simulated hospital nodes
  • Differential privacy for formal privacy guarantees
  • Comprehensive evaluation & comparison

Usage:
    python main.py
"""

import os
import sys
import json
import numpy as np

# Fix Windows console encoding for Unicode characters
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from utils.helpers import (
    preprocess_dataframe, split_test_set, prepare_hospital_data, set_seed
)
from data.synthetic_generator import generate_synthetic_data, partition_data_across_hospitals
from training.federated_trainer import FederatedTrainer
from evaluation.evaluator import (
    evaluate_model, train_centralized_model, plot_training_comparison,
    plot_privacy_utility_tradeoff, plot_hospital_data_distribution,
    print_results_table,
)
from privacy.privacy_metrics import compute_all_privacy_metrics


def main():
    set_seed(config.RANDOM_SEED)
    os.makedirs("results", exist_ok=True)

    # ══════════════════════════════════════════════════════════════
    # STEP 1: Generate Synthetic Patient Data
    # ══════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  STEP 1: Generating Synthetic Patient Data")
    print("═" * 60)

    full_df = generate_synthetic_data(
        n_patients=config.NUM_PATIENTS,
        seed=config.RANDOM_SEED,
    )

    # Preprocess: scale features
    X_all, y_all, scaler = preprocess_dataframe(full_df)

    # Hold out a global test set (never seen by any hospital)
    X_train_all, X_test, y_train_all, y_test = split_test_set(X_all, y_all)

    print(f"  Train set: {X_train_all.shape[0]} | Test set: {X_test.shape[0]}")

    # ══════════════════════════════════════════════════════════════
    # STEP 2: Partition Data Across Hospitals (non-IID)
    # ══════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  STEP 2: Partitioning Data Across Hospitals")
    print("═" * 60)

    # Partition the original (unscaled) dataframe, then scale per-hospital
    # We use the training portion only
    train_df = full_df.iloc[: len(X_train_all)].reset_index(drop=True)
    hospital_dfs = partition_data_across_hospitals(
        train_df, n_hospitals=config.NUM_HOSPITALS, non_iid=config.NON_IID
    )

    # Prepare hospital data (scale + split train/val)
    hospital_train_data, hospital_val_data = prepare_hospital_data(
        hospital_dfs, scaler
    )

    # Plot data distribution
    plot_hospital_data_distribution(hospital_train_data)

    # ══════════════════════════════════════════════════════════════
    # STEP 3: Train Centralized Baseline (No Privacy)
    # ══════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  STEP 3: Training Centralized Baseline")
    print("═" * 60)

    centralized_model, _ = train_centralized_model(
        X_train_all, y_train_all, X_test, y_test, epochs=50
    )
    centralized_metrics = evaluate_model(
        centralized_model, X_test, y_test, "Centralized (No Privacy)"
    )

    # ══════════════════════════════════════════════════════════════
    # STEP 4: Federated Learning WITHOUT Differential Privacy
    # ══════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  STEP 4: Federated Learning (No DP)")
    print("═" * 60)

    fl_trainer = FederatedTrainer(
        hospital_data=hospital_train_data,
        test_data=(X_test, y_test),
        val_splits=hospital_val_data,
        enable_dp=False,
    )
    fl_metrics = fl_trainer.train(
        num_rounds=config.NUM_ROUNDS,
        local_epochs=config.LOCAL_EPOCHS,
    )
    fl_model = fl_trainer.get_global_model()
    fl_eval = evaluate_model(fl_model, X_test, y_test, "Federated (No DP)")

    # ══════════════════════════════════════════════════════════════
    # STEP 5: Federated Learning WITH Differential Privacy
    # ══════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  STEP 5: Federated Learning + Differential Privacy")
    print("═" * 60)

    fl_dp_trainer = FederatedTrainer(
        hospital_data=hospital_train_data,
        test_data=(X_test, y_test),
        val_splits=hospital_val_data,
        enable_dp=True,
    )
    fl_dp_metrics = fl_dp_trainer.train(
        num_rounds=config.NUM_ROUNDS,
        local_epochs=config.LOCAL_EPOCHS,
    )
    fl_dp_model = fl_dp_trainer.get_global_model()
    fl_dp_eval = evaluate_model(fl_dp_model, X_test, y_test, "Federated + DP")

    # ══════════════════════════════════════════════════════════════
    # STEP 6: Evaluate Local-Only Models (no collaboration)
    # ══════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  STEP 6: Training Local-Only Models (No Collaboration)")
    print("═" * 60)

    local_metrics_list = []
    for i, (X_h, y_h) in enumerate(hospital_train_data):
        from training.local_trainer import LocalTrainer
        from models.local_model import create_model

        local_model = create_model(input_dim=config.NUM_FEATURES)
        initial_weights = local_model.state_dict()

        trainer = LocalTrainer(
            hospital_id=i, train_data=X_h, train_labels=y_h
        )
        # Train for same total epochs as federated
        for _ in range(config.NUM_ROUNDS):
            updated_w, _ = trainer.train_one_round(
                global_weights=initial_weights, local_epochs=config.LOCAL_EPOCHS
            )
            initial_weights = updated_w

        local_model.load_state_dict(updated_w)
        local_eval = evaluate_model(
            local_model, X_test, y_test, f"Local Hospital {i}"
        )
        local_metrics_list.append(local_eval)
        print(f"  Hospital {i}: Acc={local_eval['accuracy']:.4f} | "
              f"AUC={local_eval['auc']:.4f}")

    # Average local performance
    avg_local = {
        "model_name": "Local-Only (Average)",
        "accuracy": np.mean([m["accuracy"] for m in local_metrics_list]),
        "auc": np.mean([m["auc"] for m in local_metrics_list]),
        "f1": np.mean([m["f1"] for m in local_metrics_list]),
        "precision": np.mean([m["precision"] for m in local_metrics_list]),
        "recall": np.mean([m["recall"] for m in local_metrics_list]),
    }

    # ══════════════════════════════════════════════════════════════
    # STEP 7: Privacy Analysis
    # ══════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  STEP 7: Privacy Analysis")
    print("═" * 60)

    # Synthetic data privacy metrics
    # Generate a fresh synthetic dataset and compare with the original
    from data.synthetic_generator import generate_synthetic_data as gen_syn
    synthetic_df = gen_syn(n_patients=1000, seed=99)  # different seed
    privacy_metrics = compute_all_privacy_metrics(
        synthetic_df=synthetic_df,
        real_df=full_df.sample(1000, random_state=42),
        model=fl_dp_model,
        train_data=X_train_all[:500],
        test_data=X_test[:500],
        train_labels=y_train_all[:500],
        test_labels=y_test[:500],
    )

    print("\n  Privacy Metrics:")
    for k, v in privacy_metrics.items():
        print(f"    {k}: {v:.4f}")

    # ══════════════════════════════════════════════════════════════
    # STEP 8: Privacy-Utility Tradeoff Analysis
    # ══════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  STEP 8: Privacy-Utility Tradeoff")
    print("═" * 60)

    tradeoff_results = []
    for eps in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        # Update DP config temporarily
        import config as cfg
        old_eps = cfg.DP_EPSILON
        old_noise = cfg.DP_NOISE_MULTIPLIER
        cfg.DP_EPSILON = eps
        cfg.DP_NOISE_MULTIPLIER = max(0.01, 1.0 / eps)

        trainer_tmp = FederatedTrainer(
            hospital_data=hospital_train_data,
            test_data=(X_test, y_test),
            val_splits=hospital_val_data,
            enable_dp=True,
        )
        trainer_tmp.train(num_rounds=15, local_epochs=2, verbose=False)
        tmp_model = trainer_tmp.get_global_model()
        tmp_eval = evaluate_model(tmp_model, X_test, y_test, f"ε={eps}")
        tradeoff_results.append({
            "epsilon": eps,
            "accuracy": tmp_eval["accuracy"],
            "auc": tmp_eval["auc"],
        })
        print(f"  ε={eps:>5.1f} → Acc: {tmp_eval['accuracy']:.4f} | "
              f"AUC: {tmp_eval['auc']:.4f}")

        cfg.DP_EPSILON = old_eps
        cfg.DP_NOISE_MULTIPLIER = old_noise

    plot_privacy_utility_tradeoff(tradeoff_results)

    # ══════════════════════════════════════════════════════════════
    # STEP 9: Final Comparison
    # ══════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  STEP 9: Final Results Comparison")
    print("═" * 60)

    all_results = {
        "Centralized (No Privacy)": centralized_metrics,
        "Federated (No DP)": fl_eval,
        "Federated + DP (ε=1.0)": fl_dp_eval,
        "Local-Only (Average)": avg_local,
    }
    print_results_table(all_results)

    # Plot training comparison
    plot_training_comparison(
        fl_metrics, fl_dp_metrics, centralized_metrics
    )

    # Save results to JSON
    serializable_results = {}
    for name, m in all_results.items():
        serializable_results[name] = {
            k: float(v) if isinstance(v, (np.floating, float)) else v
            for k, v in m.items()
        }
    serializable_results["privacy_metrics"] = {
        k: float(v) for k, v in privacy_metrics.items()
    }

    results_path = "results/experiment_results.json"
    with open(results_path, "w") as f:
        json.dump(serializable_results, f, indent=2)
    print(f"  [Results saved] {results_path}")

    # ══════════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  EXPERIMENT COMPLETE")
    print("═" * 60)
    print(f"""
  Key Findings:
  ─────────────
  • Centralized model accuracy:  {centralized_metrics['accuracy']:.4f} (upper bound, no privacy)
  • Federated model accuracy:    {fl_eval['accuracy']:.4f} (privacy via data isolation)
  • Federated + DP accuracy:     {fl_dp_eval['accuracy']:.4f} (formal ε={config.DP_EPSILON} guarantee)
  • Local-only average accuracy: {avg_local['accuracy']:.4f} (no collaboration)

  Privacy Highlights:
  ─────────────────
  • Synthetic data DCR (min):     {privacy_metrics.get('dcr_min', 0):.4f}
  • MIA advantage:                {privacy_metrics.get('mia_advantage', 0):.4f} (lower = better)
  
  Generated files in results/:
  • training_comparison.png       — Training curves comparison
  • privacy_utility_tradeoff.png  — ε vs accuracy tradeoff
  • data_distribution.png         — Hospital data distribution
  • experiment_results.json       — All numerical results
""")


if __name__ == "__main__":
    main()
