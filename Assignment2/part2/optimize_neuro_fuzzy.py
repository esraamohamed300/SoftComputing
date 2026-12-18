"""Systematic Neuro-Fuzzy Optimization on Train (5-fold CV) and Validation ONLY.

Never accesses the test set during optimization or threshold selection.
Logs every experiment (successful and unsuccessful) to CSV and JSON.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import skfuzzy as fuzz
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from fuzzy_system import RANGES as BASE_RANGES, SETS as BASE_SETS, heart_rate_percent
from neuro_fuzzy import (
    PEAKS,
    PROBABILITY_SETS_5,
    RISK_CATEGORIES,
    RULES_B as ORIG_RULES_B,
    score_to_category,
)
from neural_network import NeuralNetwork
from preprocess import Preprocessor, split_data

# ---------------------------------------------------------------------------
# 1. Membership Function Configurations
# ---------------------------------------------------------------------------

PROB_RUSPINI_5 = {
    "very_low": [0.0, 0.0, 0.0, 0.25],
    "low": [0.0, 0.25, 0.25, 0.50],
    "medium": [0.25, 0.50, 0.50, 0.75],
    "high": [0.50, 0.75, 0.75, 1.00],
    "very_high": [0.75, 1.00, 1.00, 1.00],
}

OLDPEAK_CONSERVATIVE = {
    "normal": [-3.0, -3.0, 1.0, 2.0],
    "moderate": [1.0, 2.0, 2.0, 3.0],
    "severe": [2.0, 3.0, 7.0, 7.0],
}

HR_CONSERVATIVE = {
    "low": [0.0, 0.0, 65.0, 75.0],
    "normal": [65.0, 75.0, 150.0, 150.0],
}

HR_MODERATE = {
    "low": [0.0, 0.0, 70.0, 82.0],
    "normal": [70.0, 82.0, 150.0, 150.0],
}

MF_CONFIGS = {
    "mf_orig": {
        "probability": PROBABILITY_SETS_5,
        "oldpeak": BASE_SETS["oldpeak"],
        "heart_rate": BASE_SETS["heart_rate"],
    },
    "mf_ruspini_orig_hr_op": {
        "probability": PROB_RUSPINI_5,
        "oldpeak": BASE_SETS["oldpeak"],
        "heart_rate": BASE_SETS["heart_rate"],
    },
    "mf_ruspini_moderate_hr": {
        "probability": PROB_RUSPINI_5,
        "oldpeak": BASE_SETS["oldpeak"],
        "heart_rate": HR_MODERATE,
    },
    "mf_ruspini_conservative": {
        "probability": PROB_RUSPINI_5,
        "oldpeak": OLDPEAK_CONSERVATIVE,
        "heart_rate": HR_CONSERVATIVE,
    },
}

# ---------------------------------------------------------------------------
# 2. Rule Configurations (optional weights; default weight = 1.0)
# ---------------------------------------------------------------------------

def _with_weight(rules, default_w=1.0):
    out = []
    for item in rules:
        if len(item) == 2:
            out.append((item[0], item[1], default_w))
        else:
            out.append(item)
    return out


# Balanced & NN-anchored: avoids escalating on low HR% alone when oldpeak is normal
RULES_BALANCED_ANCHOR = _with_weight([
    # very_low
    ({"probability": "very_low", "oldpeak": "normal"}, "Very Low"),
    ({"probability": "very_low", "oldpeak": "moderate", "heart_rate": "normal"}, "Very Low"),
    ({"probability": "very_low", "oldpeak": "moderate", "heart_rate": "low"}, "Low"),
    ({"probability": "very_low", "oldpeak": "severe", "heart_rate": "normal"}, "Low"),
    ({"probability": "very_low", "oldpeak": "severe", "heart_rate": "low"}, "Medium"),
    # low
    ({"probability": "low", "oldpeak": "normal"}, "Low"),
    ({"probability": "low", "oldpeak": "moderate", "heart_rate": "normal"}, "Low"),
    ({"probability": "low", "oldpeak": "moderate", "heart_rate": "low"}, "Medium"),
    ({"probability": "low", "oldpeak": "severe", "heart_rate": "normal"}, "Medium"),
    ({"probability": "low", "oldpeak": "severe", "heart_rate": "low"}, "High"),
    # medium
    ({"probability": "medium", "oldpeak": "normal"}, "Medium"),
    ({"probability": "medium", "oldpeak": "moderate", "heart_rate": "normal"}, "Medium"),
    ({"probability": "medium", "oldpeak": "moderate", "heart_rate": "low"}, "High"),
    ({"probability": "medium", "oldpeak": "severe"}, "High"),
    # high
    ({"probability": "high", "oldpeak": "normal"}, "High"),
    ({"probability": "high", "oldpeak": "moderate", "heart_rate": "normal"}, "High"),
    ({"probability": "high", "oldpeak": "moderate", "heart_rate": "low"}, "Very High"),
    ({"probability": "high", "oldpeak": "severe"}, "Very High"),
    # very_high
    ({"probability": "very_high"}, "Very High"),
])

# Bidirectional: allows normal oldpeak + normal HR to slightly soften medium/high borderline cases
RULES_BIDIRECTIONAL = _with_weight([
    # very_low
    ({"probability": "very_low", "oldpeak": "normal"}, "Very Low"),
    ({"probability": "very_low", "oldpeak": "moderate"}, "Low"),
    ({"probability": "very_low", "oldpeak": "severe"}, "Medium"),
    # low
    ({"probability": "low", "oldpeak": "normal", "heart_rate": "normal"}, "Very Low"),
    ({"probability": "low", "oldpeak": "normal", "heart_rate": "low"}, "Low"),
    ({"probability": "low", "oldpeak": "moderate", "heart_rate": "normal"}, "Low"),
    ({"probability": "low", "oldpeak": "moderate", "heart_rate": "low"}, "Medium"),
    ({"probability": "low", "oldpeak": "severe"}, "Medium"),
    # medium
    ({"probability": "medium", "oldpeak": "normal", "heart_rate": "normal"}, "Low"),
    ({"probability": "medium", "oldpeak": "normal", "heart_rate": "low"}, "Medium"),
    ({"probability": "medium", "oldpeak": "moderate"}, "Medium"),
    ({"probability": "medium", "oldpeak": "severe"}, "High"),
    # high
    ({"probability": "high", "oldpeak": "normal", "heart_rate": "normal"}, "Medium"),
    ({"probability": "high", "oldpeak": "normal", "heart_rate": "low"}, "High"),
    ({"probability": "high", "oldpeak": "moderate"}, "High"),
    ({"probability": "high", "oldpeak": "severe"}, "Very High"),
    # very_high
    ({"probability": "very_high", "oldpeak": "normal", "heart_rate": "normal"}, "High"),
    ({"probability": "very_high", "oldpeak": "normal", "heart_rate": "low"}, "Very High"),
    ({"probability": "very_high", "oldpeak": "moderate"}, "Very High"),
    ({"probability": "very_high", "oldpeak": "severe"}, "Very High"),
])

# Weighted NN-Primary + Gentle Clinical Modifiers
# NN probability rules have weight 1.0; Oldpeak/HR modifier rules have weight 0.25
RULES_WEIGHTED_GENTLE = [
    ({"probability": "very_low"}, "Very Low", 1.0),
    ({"probability": "low"}, "Low", 1.0),
    ({"probability": "medium"}, "Medium", 1.0),
    ({"probability": "high"}, "High", 1.0),
    ({"probability": "very_high"}, "Very High", 1.0),
    # Gentle clinical modifiers (weight 0.25)
    ({"probability": "very_low", "oldpeak": "severe"}, "Medium", 0.25),
    ({"probability": "low", "oldpeak": "severe"}, "Medium", 0.25),
    ({"probability": "low", "oldpeak": "moderate", "heart_rate": "low"}, "Medium", 0.25),
    ({"probability": "medium", "oldpeak": "normal", "heart_rate": "normal"}, "Low", 0.20),
    ({"probability": "medium", "oldpeak": "severe"}, "High", 0.30),
    ({"probability": "medium", "oldpeak": "moderate", "heart_rate": "low"}, "High", 0.25),
    ({"probability": "high", "oldpeak": "normal", "heart_rate": "normal"}, "Medium", 0.15),
    ({"probability": "high", "oldpeak": "severe"}, "Very High", 0.30),
]

# Probability-only + mild Oldpeak-only (testing reduced HR influence)
RULES_OLDPEAK_ONLY_MOD = [
    ({"probability": "very_low"}, "Very Low", 1.0),
    ({"probability": "low"}, "Low", 1.0),
    ({"probability": "medium"}, "Medium", 1.0),
    ({"probability": "high"}, "High", 1.0),
    ({"probability": "very_high"}, "Very High", 1.0),
    ({"probability": "low", "oldpeak": "severe"}, "Medium", 0.30),
    ({"probability": "medium", "oldpeak": "severe"}, "High", 0.30),
    ({"probability": "medium", "oldpeak": "normal"}, "Low", 0.15),
    ({"probability": "high", "oldpeak": "severe"}, "Very High", 0.30),
]

RULE_CONFIGS = {
    "rules_orig": _with_weight(ORIG_RULES_B, 1.0),
    "rules_balanced_anchor": RULES_BALANCED_ANCHOR,
    "rules_bidirectional": RULES_BIDIRECTIONAL,
    "rules_weighted_gentle": RULES_WEIGHTED_GENTLE,
    "rules_oldpeak_mod": RULES_OLDPEAK_ONLY_MOD,
}

# ---------------------------------------------------------------------------
# 3. Configurable Fuzzy Engine
# ---------------------------------------------------------------------------

OUT_X = np.linspace(0.0, 100.0, 201)
OUT_MFS = {
    "Very Low": fuzz.trapmf(OUT_X, [0, 0, 0, 25]),
    "Low": fuzz.trapmf(OUT_X, [0, 25, 25, 50]),
    "Medium": fuzz.trapmf(OUT_X, [25, 50, 50, 75]),
    "High": fuzz.trapmf(OUT_X, [50, 75, 75, 100]),
    "Very High": fuzz.trapmf(OUT_X, [75, 100, 100, 100]),
}


class ConfigurableFuzzySystem:
    def __init__(self, mf_sets: dict, rules: list, defuzz_method: str = "weighted_avg_max"):
        self.sets = mf_sets
        self.rules = rules
        self.defuzz_method = defuzz_method
        self.ranges = {
            "probability": BASE_RANGES["probability"],
            "oldpeak": BASE_RANGES["oldpeak"],
            "heart_rate": BASE_RANGES["heart_rate"],
        }
        self._mfs = {
            name: {
                label: fuzz.trapmf(self.ranges[name], pts)
                for label, pts in label_map.items()
            }
            for name, label_map in self.sets.items()
        }

    def evaluate(self, probability: float, oldpeak: float, heart_rate: float) -> tuple[float, str]:
        inputs = {"probability": probability, "oldpeak": oldpeak, "heart_rate": heart_rate}
        degrees = {}
        for name, val in inputs.items():
            x = self.ranges[name]
            clipped = float(np.clip(val, x[0], x[-1]))
            degrees[name] = {
                label: float(fuzz.interp_membership(x, mf, clipped))
                for label, mf in self._mfs[name].items()
            }

        if self.defuzz_method == "weighted_avg_max":
            strengths = {c: 0.0 for c in RISK_CATEGORIES}
            for conds, level, weight in self.rules:
                s = min(degrees[n][l] for n, l in conds.items()) * weight
                if s > strengths[level]:
                    strengths[level] = s
            total = sum(strengths.values())
            if total == 0.0:
                raise ValueError("No rule activated")
            score = sum(strengths[c] * PEAKS[c] for c in RISK_CATEGORIES) / total

        elif self.defuzz_method == "weighted_avg_sum":
            # Additive aggregation preserves proportional contributions of weighted rules
            num, den = 0.0, 0.0
            for conds, level, weight in self.rules:
                s = min(degrees[n][l] for n, l in conds.items()) * weight
                num += s * PEAKS[level]
                den += s
            if den == 0.0:
                raise ValueError("No rule activated")
            score = num / den

        elif self.defuzz_method == "centroid_mamdani":
            strengths = {c: 0.0 for c in RISK_CATEGORIES}
            for conds, level, weight in self.rules:
                s = min(degrees[n][l] for n, l in conds.items()) * weight
                if s > strengths[level]:
                    strengths[level] = s
            agg = np.zeros_like(OUT_X)
            for c in RISK_CATEGORIES:
                agg = np.fmax(agg, np.fmin(strengths[c], OUT_MFS[c]))
            if agg.sum() == 0.0:
                raise ValueError("No rule activated")
            score = float(fuzz.defuzz(OUT_X, agg, "centroid"))

        else:
            raise ValueError(f"Unknown defuzz_method: {self.defuzz_method}")

        return float(score), score_to_category(float(score))


# ---------------------------------------------------------------------------
# 4. Threshold Objectives & CV Evaluation
# ---------------------------------------------------------------------------

def find_threshold(y_true: np.ndarray, scores: np.ndarray, objective: str) -> float:
    best_thr = float(np.unique(scores)[0])
    best_val = -1.0
    for thr in np.unique(scores):
        preds = (scores >= thr).astype(int)
        if objective == "max_f1":
            val = float(f1_score(y_true, preds, zero_division=0))
        elif objective == "max_balanced_acc":
            val = float(balanced_accuracy_score(y_true, preds))
        elif objective == "max_youden_j":
            tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
            sens = tp / (tp + fn) if (tp + fn) else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            val = sens + spec - 1.0
        else:
            raise ValueError(objective)
        if val > best_val:
            best_val = val
            best_thr = float(thr)
    return best_thr


def cv_evaluate(y: np.ndarray, scores: np.ndarray, objective: str, n_splits: int = 5) -> dict:
    """5-fold stratified CV on train set: threshold selected on 4 folds, evaluated on 5th."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs, f1s, precs, recs, aucs = [], [], [], [], []
    for tr_idx, va_idx in skf.split(scores, y):
        thr = find_threshold(y[tr_idx], scores[tr_idx], objective)
        pred = (scores[va_idx] >= thr).astype(int)
        accs.append(accuracy_score(y[va_idx], pred))
        f1s.append(f1_score(y[va_idx], pred, zero_division=0))
        precs.append(precision_score(y[va_idx], pred, zero_division=0))
        recs.append(recall_score(y[va_idx], pred, zero_division=0))
        aucs.append(roc_auc_score(y[va_idx], scores[va_idx]))
    return {
        "cv_acc": round(float(np.mean(accs)), 4),
        "cv_prec": round(float(np.mean(precs)), 4),
        "cv_rec": round(float(np.mean(recs)), 4),
        "cv_f1": round(float(np.mean(f1s)), 4),
        "cv_auc": round(float(np.mean(aucs)), 4),
    }


def main():
    raw_df = pd.read_csv("../../heart.csv")
    train_df, val_df, _ = split_data(raw_df)
    prep = Preprocessor.load("../../preprocessor.json")
    model = NeuralNetwork.load("../../heart_model.json")

    def prep_inputs(df):
        X, _ = prep.transform(df)
        probs = np.array([float(p[0]) for p in model.predict(X)])
        oldpeak = df["Oldpeak"].values.astype(float)
        hr_pct = np.array([heart_rate_percent(a, m) for a, m in zip(df["Age"], df["MaxHR"])], dtype=float)
        y = df["HeartDisease"].values.astype(int)
        return y, probs, oldpeak, hr_pct

    y_tr, p_tr, o_tr, h_tr = prep_inputs(train_df)
    y_va, p_va, o_va, h_va = prep_inputs(val_df)

    experiments = []
    exp_idx = 0

    # Baseline NN Only (0.5 and CV/Val-optimized)
    for obj in ["fixed_0.5", "max_f1", "max_balanced_acc", "max_youden_j"]:
        exp_idx += 1
        if obj == "fixed_0.5":
            thr = 0.5
            cv_m = {
                "cv_acc": round(float(accuracy_score(y_tr, (p_tr >= 0.5).astype(int))), 4),
                "cv_prec": round(float(precision_score(y_tr, (p_tr >= 0.5).astype(int))), 4),
                "cv_rec": round(float(recall_score(y_tr, (p_tr >= 0.5).astype(int))), 4),
                "cv_f1": round(float(f1_score(y_tr, (p_tr >= 0.5).astype(int))), 4),
                "cv_auc": round(float(roc_auc_score(y_tr, p_tr)), 4),
            }
        else:
            cv_m = cv_evaluate(y_tr, p_tr, obj)
            thr = find_threshold(y_va, p_va, obj)
        pred_va = (p_va >= thr).astype(int)
        tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_va, pred_va, labels=[0, 1]).ravel()]
        experiments.append({
            "exp_id": f"NN_{exp_idx:02d}",
            "system": "NN_Only",
            "mf_config": "none",
            "rule_config": "none",
            "defuzz_method": "none",
            "threshold_obj": obj,
            "threshold": round(thr, 4),
            **cv_m,
            "val_acc": round(float(accuracy_score(y_va, pred_va)), 4),
            "val_prec": round(float(precision_score(y_va, pred_va, zero_division=0)), 4),
            "val_rec": round(float(recall_score(y_va, pred_va, zero_division=0)), 4),
            "val_f1": round(float(f1_score(y_va, pred_va, zero_division=0)), 4),
            "val_auc": round(float(roc_auc_score(y_va, p_va)), 4),
            "val_fp": fp,
            "val_fn": fn,
        })

    # Systematic Hybrid Grid
    grid = [
        # Original Hybrid baseline
        ("mf_orig", "rules_orig", "weighted_avg_max"),
        # Effect of Ruspini probability MFs
        ("mf_ruspini_orig_hr_op", "rules_orig", "weighted_avg_max"),
        # Effect of Balanced Anchor rules across MFs & defuzzifiers
        ("mf_orig", "rules_balanced_anchor", "weighted_avg_max"),
        ("mf_ruspini_orig_hr_op", "rules_balanced_anchor", "weighted_avg_max"),
        ("mf_ruspini_moderate_hr", "rules_balanced_anchor", "weighted_avg_max"),
        ("mf_ruspini_conservative", "rules_balanced_anchor", "weighted_avg_max"),
        ("mf_ruspini_conservative", "rules_balanced_anchor", "weighted_avg_sum"),
        ("mf_ruspini_conservative", "rules_balanced_anchor", "centroid_mamdani"),
        # Effect of Bidirectional rules
        ("mf_ruspini_orig_hr_op", "rules_bidirectional", "weighted_avg_max"),
        ("mf_ruspini_moderate_hr", "rules_bidirectional", "weighted_avg_max"),
        ("mf_ruspini_conservative", "rules_bidirectional", "weighted_avg_sum"),
        # Effect of Weighted Gentle clinical modifiers
        ("mf_ruspini_orig_hr_op", "rules_weighted_gentle", "weighted_avg_sum"),
        ("mf_ruspini_moderate_hr", "rules_weighted_gentle", "weighted_avg_sum"),
        ("mf_ruspini_conservative", "rules_weighted_gentle", "weighted_avg_sum"),
        ("mf_ruspini_conservative", "rules_weighted_gentle", "weighted_avg_max"),
        ("mf_ruspini_conservative", "rules_weighted_gentle", "centroid_mamdani"),
        # Effect of Oldpeak-only gentle modifier (isolating HR influence)
        ("mf_ruspini_conservative", "rules_oldpeak_mod", "weighted_avg_sum"),
    ]

    for mf_name, rule_name, defuzz_name in grid:
        fs = ConfigurableFuzzySystem(MF_CONFIGS[mf_name], RULE_CONFIGS[rule_name], defuzz_name)
        s_tr = np.array([fs.evaluate(p, o, h)[0] for p, o, h in zip(p_tr, o_tr, h_tr)])
        s_va = np.array([fs.evaluate(p, o, h)[0] for p, o, h in zip(p_va, o_va, h_va)])

        for obj in ["max_f1", "max_balanced_acc", "max_youden_j"]:
            exp_idx += 1
            cv_m = cv_evaluate(y_tr, s_tr, obj)
            thr = find_threshold(y_va, s_va, obj)
            pred_va = (s_va >= thr).astype(int)
            tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_va, pred_va, labels=[0, 1]).ravel()]
            experiments.append({
                "exp_id": f"HYB_{exp_idx:02d}",
                "system": "Hybrid",
                "mf_config": mf_name,
                "rule_config": rule_name,
                "defuzz_method": defuzz_name,
                "threshold_obj": obj,
                "threshold": round(thr, 4),
                **cv_m,
                "val_acc": round(float(accuracy_score(y_va, pred_va)), 4),
                "val_prec": round(float(precision_score(y_va, pred_va, zero_division=0)), 4),
                "val_rec": round(float(recall_score(y_va, pred_va, zero_division=0)), 4),
                "val_f1": round(float(f1_score(y_va, pred_va, zero_division=0)), 4),
                "val_auc": round(float(roc_auc_score(y_va, s_va)), 4),
                "val_fp": fp,
                "val_fn": fn,
            })

    exp_df = pd.DataFrame(experiments)
    out_dir = Path("optimization_history")
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_df.to_csv(out_dir / "optimization_experiments.csv", index=False)
    with open(out_dir / "optimization_experiments.json", "w") as f:
        json.dump(experiments, f, indent=2)

    print("Top 10 Hybrid Experiments by Validation F1:")
    hyb = exp_df[exp_df["system"] == "Hybrid"].sort_values(
        ["val_f1", "val_auc", "cv_f1"], ascending=False
    )
    print(hyb.head(10)[["exp_id", "mf_config", "rule_config", "defuzz_method", "threshold_obj", "threshold", "cv_f1", "cv_auc", "val_acc", "val_prec", "val_rec", "val_f1", "val_auc", "val_fp", "val_fn"]].to_string(index=False))
    print("\nNN Baselines:")
    print(exp_df[exp_df["system"] == "NN_Only"][["exp_id", "threshold_obj", "threshold", "cv_f1", "cv_auc", "val_acc", "val_prec", "val_rec", "val_f1", "val_auc", "val_fp", "val_fn"]].to_string(index=False))


if __name__ == "__main__":
    main()
