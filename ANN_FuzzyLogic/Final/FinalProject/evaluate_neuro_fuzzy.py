
from __future__ import annotations

from paths import HEART_CSV, MODEL_JSON, PREPROCESSOR_JSON, RESULTS_DIR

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

POSITIVE_CATEGORIES = ("High", "Very High")

# system name -> (continuous score column, category column or None)
SYSTEMS = {
    "original_nn": ("nn_probability", None),
    "baseline_5level": ("baseline_score", "baseline_category"),
    "config_a": ("config_a_score", "config_a_category"),
    "config_b": ("config_b_score", "config_b_category"),
}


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
    parser = argparse.ArgumentParser(description="Evaluate NN, baseline, Config A and Config B")
    parser.add_argument("--data", default=str(HEART_CSV), help="Path to heart.csv")
    parser.add_argument("--preprocessor", default=str(PREPROCESSOR_JSON), help="Path to preprocessor.json")
    parser.add_argument("--model", default=str(MODEL_JSON), help="Path to heart_model.json")
    parser.add_argument("--out-dir", default=str(RESULTS_DIR), help="Directory to save outputs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Same dataset, preprocessing and split as the NN training
    train_df, val_df, test_df = split_data(pd.read_csv(args.data))

    # 2. Sequential pipeline: preprocessing -> NN -> baseline / Config A / Config B
    pipeline = NeuroFuzzyPipeline(args.preprocessor, args.model)
    all_preds = pd.concat([
        pipeline.predict_dataset(train_df, "train"),
        pipeline.predict_dataset(val_df, "val"),
        pipeline.predict_dataset(test_df, "test"),
    ], ignore_index=True)

    # Binary decisions (fixed rules, no tuning)
    for name, (_, cat_col) in SYSTEMS.items():
        if cat_col:
            all_preds[f"{name}_pred"] = all_preds[cat_col].isin(POSITIVE_CATEGORIES).astype(int)
    all_preds["original_nn_pred"] = all_preds["nn_pred_05"]

    test = all_preds[all_preds["split"] == "test"].reset_index(drop=True)
    y_test = test["HeartDisease"].values

    # 3. Binary metrics for all four systems
    classification = {}
    for name, (score_col, _) in SYSTEMS.items():
        classification[name] = compute_classification_metrics(
            y_test, test[f"{name}_pred"].values, test[score_col].values)

    # 4. Risk-category distribution and actual disease rate (the three 5-level systems)
    stratification = {
        name: compute_stratification(test, score_col, cat_col)
        for name, (score_col, cat_col) in SYSTEMS.items() if cat_col
    }

    # 5. Save outputs
    all_preds.to_csv(out_dir / "patient_predictions.csv", index=False)

    pd.DataFrame([
        {"system": name, **{k: v for k, v in m.items() if k != "confusion_matrix"},
         **{k: m["confusion_matrix"][k] for k in ("tn", "fp", "fn", "tp")}}
        for name, m in classification.items()
    ]).to_csv(out_dir / "comparison.csv", index=False)

    pd.concat([pd.DataFrame(st["table"]).assign(system=name)
               for name, st in stratification.items()],
              ignore_index=True).to_csv(out_dir / "stratification.csv", index=False)

    with open(out_dir / "evaluation_summary.json", "w") as f:
        json.dump({
            "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
            "nn_threshold": 0.5,
            "five_level_positive_rule": list(POSITIVE_CATEGORIES),
            "classification_test": classification,
            "stratification_test": stratification,
        }, f, indent=2)

    # 6. Console  
    print(f"Split sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} "
          f"(test positives = {int(y_test.sum())})")
    print("Binary rule: original NN = probability >= 0.5; 5-level systems = High or Very High\n")
    print("=== TEST: CLASSIFICATION METRICS ===")
    for name, m in classification.items():
        cm = m["confusion_matrix"]
        print(f"{name:<16} | Acc={m['accuracy']:.4f}  Prec={m['precision']:.4f}  "
              f"Rec={m['recall']:.4f}  F1={m['f1_score']:.4f}  AUC={m['roc_auc']:.4f}  "
              f"CM=[[TN={cm['tn']}, FP={cm['fp']}], [FN={cm['fn']}, TP={cm['tp']}]]")
    print("\n=== TEST: RISK CATEGORY DISTRIBUTION AND DISEASE RATE ===")
    titles = {"baseline_5level": "Baseline (NN probability split directly, no fuzzy)",
              "config_a": "Neuro-Fuzzy Config A (Probability only)",
              "config_b": "Neuro-Fuzzy Config B (Probability + Oldpeak + HR%)"}
    for name, st in stratification.items():
        print()
        print(format_stratification_markdown(titles[name], st))
    print(f"\nSaved all outputs to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
