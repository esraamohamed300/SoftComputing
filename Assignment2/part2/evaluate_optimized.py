"""Final frozen evaluation on the untouched test set, plus sensitivity analysis."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_neuro_fuzzy import compute_classification_metrics, compute_stratification
from neuro_fuzzy import NeuroFuzzyPipeline, build_config_b
from optimized_neuro_fuzzy import (
    FROZEN_HYBRID_THRESHOLD,
    FROZEN_NN_OPT_THRESHOLD,
    OptimizedNeuroFuzzyPipeline,
    build_optimized_hybrid,
)
from preprocess import split_data


def run_sensitivity_comparison() -> dict:
    """Compare input sensitivity of Original Hybrid vs Optimized Hybrid."""
    orig = build_config_b()
    opt = build_optimized_hybrid()

    def sweep(fs):
        base = fs.evaluate({"probability": 0.5, "oldpeak": 1.0, "heart_rate": 85.0})[0]
        p_vals = [fs.evaluate({"probability": float(p), "oldpeak": 1.0, "heart_rate": 85.0})[0] for p in np.linspace(0, 1, 11)]
        o_vals = [fs.evaluate({"probability": 0.5, "oldpeak": float(o), "heart_rate": 85.0})[0] for o in np.linspace(-2, 6, 9)]
        h_vals = [fs.evaluate({"probability": 0.5, "oldpeak": 1.0, "heart_rate": float(h)})[0] for h in np.linspace(50, 120, 8)]
        return {
            "baseline_p05_o1_hr85": round(base, 2),
            "prob_range": round(max(p_vals) - min(p_vals), 2),
            "oldpeak_range": round(max(o_vals) - min(o_vals), 2),
            "hr_range": round(max(h_vals) - min(h_vals), 2),
            "prob_sweep": [round(v, 2) for v in p_vals],
            "oldpeak_sweep": [round(v, 2) for v in o_vals],
            "hr_sweep": [round(v, 2) for v in h_vals],
        }

    return {"original_hybrid": sweep(orig), "optimized_hybrid": sweep(opt)}


def main():
    raw_df = pd.read_csv("../../heart.csv")
    train_df, val_df, test_df = split_data(raw_df)

    orig_pipe = NeuroFuzzyPipeline("../../preprocessor.json", "../../heart_model.json")
    opt_pipe = OptimizedNeuroFuzzyPipeline("../../preprocessor.json", "../../heart_model.json")

    all_orig = pd.concat([
        orig_pipe.predict_dataset(train_df, "train"),
        orig_pipe.predict_dataset(val_df, "val"),
        orig_pipe.predict_dataset(test_df, "test"),
    ], ignore_index=True)

    all_opt = pd.concat([
        opt_pipe.predict_dataset(train_df, "train"),
        opt_pipe.predict_dataset(val_df, "val"),
        opt_pipe.predict_dataset(test_df, "test"),
    ], ignore_index=True)

    # Merge into unified patient predictions table
    merged = all_orig.copy()
    merged["nn_pred_opt"] = all_opt["nn_pred_opt"]
    merged["orig_hybrid_pred"] = (merged["config_b_score"] >= 50.0).astype(int)
    merged["opt_hybrid_score"] = all_opt["opt_hybrid_score"]
    merged["opt_hybrid_category"] = all_opt["opt_hybrid_category"]
    merged["opt_hybrid_pred"] = all_opt["opt_hybrid_pred"]

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_dir / "optimized_patient_predictions.csv", index=False)

    # Evaluate on the untouched TEST set (n=137)
    test_df_m = merged[merged["split"] == "test"].reset_index(drop=True)
    y_test = test_df_m["HeartDisease"].values

    systems = {
        "Original NN (>=0.5)": compute_classification_metrics(
            y_test, test_df_m["nn_pred_05"].values, test_df_m["nn_probability"].values
        ),
        f"Optimized NN (>={FROZEN_NN_OPT_THRESHOLD:.4f})": compute_classification_metrics(
            y_test, test_df_m["nn_pred_opt"].values, test_df_m["nn_probability"].values
        ),
        "Original Hybrid (>=50.0)": compute_classification_metrics(
            y_test, test_df_m["orig_hybrid_pred"].values, test_df_m["config_b_score"].values
        ),
        f"Optimized Hybrid (>={FROZEN_HYBRID_THRESHOLD:.2f})": compute_classification_metrics(
            y_test, test_df_m["opt_hybrid_pred"].values, test_df_m["opt_hybrid_score"].values
        ),
    }

    comp_rows = []
    for name, m in systems.items():
        cm = m["confusion_matrix"]
        comp_rows.append({
            "system": name,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "roc_auc": m["roc_auc"],
            "tn": cm["tn"],
            "fp": cm["fp"],
            "fn": cm["fn"],
            "tp": cm["tp"],
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "optimized_comparison.csv", index=False)

    # Test Risk Stratification comparison
    strat_orig = compute_stratification(test_df_m, "config_b_score", "config_b_category")
    strat_opt = compute_stratification(test_df_m, "opt_hybrid_score", "opt_hybrid_category")
    strat_a = compute_stratification(test_df_m, "config_a_score", "config_a_category")

    strat_df = pd.concat([
        pd.DataFrame(strat_a["table"]).assign(configuration="Config A (Prob Only)"),
        pd.DataFrame(strat_orig["table"]).assign(configuration="Original Hybrid (Config B)"),
        pd.DataFrame(strat_opt["table"]).assign(configuration="Optimized Hybrid (HYB_20)"),
    ], ignore_index=True)
    strat_df.to_csv(out_dir / "optimized_stratification.csv", index=False)

    sensitivity = run_sensitivity_comparison()

    summary = {
        "frozen_thresholds": {
            "nn_default": 0.5,
            "nn_optimized": round(FROZEN_NN_OPT_THRESHOLD, 6),
            "original_hybrid": 50.0,
            "optimized_hybrid": round(FROZEN_HYBRID_THRESHOLD, 4),
        },
        "test_classification": systems,
        "test_stratification": {
            "config_a": strat_a,
            "original_hybrid": strat_orig,
            "optimized_hybrid": strat_opt,
        },
        "sensitivity_analysis": sensitivity,
    }
    with open(out_dir / "optimized_evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=== FINAL UNTOUCHED TEST SET COMPARISON (n=137) ===")
    print(comp_df.to_string(index=False))
    print("\n=== TEST RISK STRATIFICATION: OPTIMIZED HYBRID (HYB_20) ===")
    print(pd.DataFrame(strat_opt["table"]).to_string(index=False))
    print(f"High+Very High Capture Rate: {strat_opt['high_risk_capture_rate_pct']:.2f}% | ROC-AUC: {strat_opt['roc_auc']:.4f}")
    print("\n=== SENSITIVITY COMPARISON ===")
    print(json.dumps(sensitivity, indent=2))


if __name__ == "__main__":
    main()
