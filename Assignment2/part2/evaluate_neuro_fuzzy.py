"""Evaluation 1 (Risk Stratification) and Evaluation 2 (NN Only vs Hybrid Neuro-Fuzzy).

Strictly avoids data leakage:
- Thresholds are selected on the validation set only and frozen before test evaluation.
- Protected files (heart.csv, preprocess.py, preprocessor.json, network.py, train_nn.py,
  heart_model.json, fuzzy_system.py) are never modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from neuro_fuzzy import RISK_CATEGORIES, NeuroFuzzyPipeline
from preprocess import split_data


def select_best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Find the threshold on `scores` (>= thr -> 1) that maximizes F1 on validation."""
    best_thr = float(np.unique(scores)[0])
    best_f1 = -1.0
    for thr in np.unique(scores):
        preds = (scores >= thr).astype(int)
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, best_f1


def compute_stratification(df: pd.DataFrame, score_col: str, cat_col: str) -> dict:
    """Compute 5-category risk stratification table, capture rates, and ROC-AUC."""
    total_patients = len(df)
    total_positives = int((df["HeartDisease"] == 1).sum())

    rows = []
    for cat in RISK_CATEGORIES:
        sub = df[df[cat_col] == cat]
        n = len(sub)
        pos = int((sub["HeartDisease"] == 1).sum())
        neg = int((sub["HeartDisease"] == 0).sum())
        pct = (n / total_patients * 100.0) if total_patients else 0.0
        rate = (pos / n * 100.0) if n else 0.0
        rows.append({
            "risk_category": cat,
            "total_patients": n,
            "pct_patients": round(pct, 2),
            "actual_positive": pos,
            "actual_negative": neg,
            "disease_rate_pct": round(rate, 2),
        })

    pos_high = int(df[df[cat_col] == "High"]["HeartDisease"].sum())
    pos_very_high = int(df[df[cat_col] == "Very High"]["HeartDisease"].sum())
    pos_captured = pos_high + pos_very_high
    pos_missed = total_positives - pos_captured

    capture_high = (pos_high / total_positives * 100.0) if total_positives else 0.0
    capture_very_high = (pos_very_high / total_positives * 100.0) if total_positives else 0.0
    capture_combined = (pos_captured / total_positives * 100.0) if total_positives else 0.0

    roc_auc = float(roc_auc_score(df["HeartDisease"].values, df[score_col].values))

    return {
        "table": rows,
        "total_patients": total_patients,
        "total_actual_positive": total_positives,
        "actual_positive_in_high": pos_high,
        "actual_positive_in_very_high": pos_very_high,
        "actual_positive_captured_high_or_very_high": pos_captured,
        "actual_positive_in_very_low_to_medium": pos_missed,
        "high_capture_rate_pct": round(capture_high, 2),
        "very_high_capture_rate_pct": round(capture_very_high, 2),
        "high_risk_capture_rate_pct": round(capture_combined, 2),
        "roc_auc": round(roc_auc, 4),
    }


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, continuous_scores: np.ndarray
) -> dict:
    """Compute binary classification metrics and continuous-score ROC-AUC."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, continuous_scores)), 4),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix_0_1": [[tn, fp], [fn, tp]],
        },
    }


def format_stratification_markdown(name: str, stats: dict) -> str:
    lines = [
        f"### {name}",
        "| Risk Category | Patients | % of Patients | Actual Positive | Actual Negative | Disease Rate (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in stats["table"]:
        lines.append(
            f"| {r['risk_category']} | {r['total_patients']} | {r['pct_patients']:.2f}% | "
            f"{r['actual_positive']} | {r['actual_negative']} | {r['disease_rate_pct']:.2f}% |"
        )
    lines.append(
        f"- Total actual positive: {stats['total_actual_positive']} | "
        f"High: {stats['actual_positive_in_high']} ({stats['high_capture_rate_pct']:.2f}%) | "
        f"Very High: {stats['actual_positive_in_very_high']} ({stats['very_high_capture_rate_pct']:.2f}%) | "
        f"Combined High+Very High Capture Rate: {stats['high_risk_capture_rate_pct']:.2f}% | "
        f"ROC-AUC: {stats['roc_auc']:.4f}"
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run Neuro-Fuzzy Integration & Evaluation")
    parser.add_argument("--data", default="../../heart.csv", help="Path to heart.csv")
    parser.add_argument("--preprocessor", default="../../preprocessor.json", help="Path to preprocessor.json")
    parser.add_argument("--model", default="../../heart_model.json", help="Path to heart_model.json")
    parser.add_argument("--out-dir", default="results", help="Directory to save outputs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset and reuse the exact completed splits
    raw_df = pd.read_csv(args.data)
    train_df, val_df, test_df = split_data(raw_df)

    # 2. Run sequential NN -> Fuzzy pipeline on each split
    pipeline = NeuroFuzzyPipeline(args.preprocessor, args.model)
    train_preds = pipeline.predict_dataset(train_df, "train")
    val_preds = pipeline.predict_dataset(val_df, "val")
    test_preds = pipeline.predict_dataset(test_df, "test")

    # 3. Select and freeze thresholds on VALIDATION ONLY (maximize F1-score)
    y_val = val_preds["HeartDisease"].values
    fuzzy_thr, val_fuzzy_f1 = select_best_f1_threshold(y_val, val_preds["config_b_score"].values)
    nn_opt_thr, val_nn_opt_f1 = select_best_f1_threshold(y_val, val_preds["nn_probability"].values)

    # Apply frozen thresholds to all splits for per-patient records
    all_preds = pd.concat([train_preds, val_preds, test_preds], ignore_index=True)
    all_preds["nn_pred_opt"] = (all_preds["nn_probability"] >= nn_opt_thr).astype(int)
    all_preds["hybrid_pred"] = (all_preds["config_b_score"] >= fuzzy_thr).astype(int)

    val_preds = all_preds[all_preds["split"] == "val"].reset_index(drop=True)
    test_preds = all_preds[all_preds["split"] == "test"].reset_index(drop=True)

    # 4. Evaluation 1: Risk Stratification (Validation and Test)
    val_strat_a = compute_stratification(val_preds, "config_a_score", "config_a_category")
    val_strat_b = compute_stratification(val_preds, "config_b_score", "config_b_category")
    test_strat_a = compute_stratification(test_preds, "config_a_score", "config_a_category")
    test_strat_b = compute_stratification(test_preds, "config_b_score", "config_b_category")

    # 5. Evaluation 2: Direct Comparison NN Only vs Hybrid Neuro-Fuzzy (Validation and Test)
    y_test = test_preds["HeartDisease"].values
    val_cls = {
        "nn_only_05": compute_classification_metrics(
            y_val, val_preds["nn_pred_05"].values, val_preds["nn_probability"].values
        ),
        "nn_only_opt": compute_classification_metrics(
            y_val, val_preds["nn_pred_opt"].values, val_preds["nn_probability"].values
        ),
        "hybrid_config_b": compute_classification_metrics(
            y_val, val_preds["hybrid_pred"].values, val_preds["config_b_score"].values
        ),
    }
    test_cls = {
        "nn_only_05": compute_classification_metrics(
            y_test, test_preds["nn_pred_05"].values, test_preds["nn_probability"].values
        ),
        "nn_only_opt": compute_classification_metrics(
            y_test, test_preds["nn_pred_opt"].values, test_preds["nn_probability"].values
        ),
        "hybrid_config_b": compute_classification_metrics(
            y_test, test_preds["hybrid_pred"].values, test_preds["config_b_score"].values
        ),
    }

    # 6. Save per-patient predictions and structured evaluation results
    all_preds.to_csv(out_dir / "patient_predictions.csv", index=False)

    strat_a_df = pd.concat([
        pd.DataFrame(val_strat_a["table"]).assign(split="val"),
        pd.DataFrame(test_strat_a["table"]).assign(split="test"),
    ], ignore_index=True)
    strat_a_df.to_csv(out_dir / "stratification_config_a.csv", index=False)

    strat_b_df = pd.concat([
        pd.DataFrame(val_strat_b["table"]).assign(split="val"),
        pd.DataFrame(test_strat_b["table"]).assign(split="test"),
    ], ignore_index=True)
    strat_b_df.to_csv(out_dir / "stratification_config_b.csv", index=False)

    cls_rows = []
    for split_label, cls_dict in [("val", val_cls), ("test", test_cls)]:
        for sys_name, m in cls_dict.items():
            cls_rows.append({
                "split": split_label,
                "system": sys_name,
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "roc_auc": m["roc_auc"],
                "tn": m["confusion_matrix"]["tn"],
                "fp": m["confusion_matrix"]["fp"],
                "fn": m["confusion_matrix"]["fn"],
                "tp": m["confusion_matrix"]["tp"],
            })
    pd.DataFrame(cls_rows).to_csv(out_dir / "nn_vs_hybrid_comparison.csv", index=False)

    summary = {
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "frozen_validation_thresholds": {
            "objective": "maximize_f1_on_validation",
            "hybrid_fuzzy_score_threshold": fuzzy_thr,
            "hybrid_val_f1": round(val_fuzzy_f1, 4),
            "nn_default_threshold": 0.5,
            "nn_optimized_threshold": round(nn_opt_thr, 6),
            "nn_optimized_val_f1": round(val_nn_opt_f1, 4),
        },
        "evaluation_1_stratification": {
            "validation": {"config_a": val_strat_a, "config_b": val_strat_b},
            "test": {"config_a": test_strat_a, "config_b": test_strat_b},
        },
        "evaluation_2_classification": {
            "validation": val_cls,
            "test": test_cls,
        },
    }
    with open(out_dir / "evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # 7. Print concise console report
    print(f"Split sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    print(f"Frozen validation thresholds -> Hybrid Fuzzy={fuzzy_thr:.2f} (val F1={val_fuzzy_f1:.4f}), "
          f"NN opt={nn_opt_thr:.4f} (val F1={val_nn_opt_f1:.4f})")
    print("\n=== EVALUATION 1: TEST RISK STRATIFICATION ===")
    print(format_stratification_markdown("Config A (Probability Only) - Test", test_strat_a))
    print()
    print(format_stratification_markdown("Config B (Prob + Oldpeak + HR%) - Test", test_strat_b))
    print("\n=== EVALUATION 2: TEST NN ONLY vs HYBRID ===")
    for sys_name, m in test_cls.items():
        cm = m["confusion_matrix"]
        print(
            f"{sys_name:<16} | Acc={m['accuracy']:.4f}  Prec={m['precision']:.4f}  "
            f"Rec={m['recall']:.4f}  F1={m['f1_score']:.4f}  AUC={m['roc_auc']:.4f}  "
            f"CM=[[TN={cm['tn']}, FP={cm['fp']}], [FN={cm['fn']}, TP={cm['tp']}]]"
        )
    print(f"\nSaved all outputs to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
