"""Frozen Optimized Neuro-Fuzzy System (HYB_20).

Selected via 5-fold Stratified CV on Train + Validation F1 maximization:
- Membership Functions: mf_ruspini_conservative
  - probability: Ruspini 5-set triangular/trapezoidal partition [0, 0.25, 0.5, 0.75, 1.0]
  - oldpeak: conservative thresholds [-3,-3,1,2], [1,2,2,3], [2,3,7,7]
  - heart_rate: conservative low threshold [0,0,65,75], [65,75,150,150]
- Rules: rules_balanced_anchor (19 NN-anchored rules, 100% grid coverage)
- Defuzzification: weighted_avg_max over PEAKS = {0, 25, 50, 75, 100}
- Frozen binary threshold (from validation max-F1): 31.0231
"""
from __future__ import annotations

import pandas as pd

from fuzzy_system import heart_rate_percent
from neuro_fuzzy import FiveLevelFuzzySystem
from neural_network import NeuralNetwork
from optimize_neuro_fuzzy import HR_CONSERVATIVE, OLDPEAK_CONSERVATIVE, PROB_RUSPINI_5, RULES_BALANCED_ANCHOR
from preprocess import Preprocessor

OPTIMIZED_SETS = {
    "probability": PROB_RUSPINI_5,
    "oldpeak": OLDPEAK_CONSERVATIVE,
    "heart_rate": HR_CONSERVATIVE,
}

# Strip default weight=1.0 tuple element to match FiveLevelFuzzySystem's (conds, level) format
OPTIMIZED_RULES = [(conds, level) for conds, level, _w in RULES_BALANCED_ANCHOR]

FROZEN_HYBRID_THRESHOLD = 31.02310202631196
FROZEN_NN_OPT_THRESHOLD = 0.3102310202631196


def build_optimized_hybrid() -> FiveLevelFuzzySystem:
    """Construct the frozen optimized 5-category fuzzy system."""
    from neuro_fuzzy import RANGES_B
    return FiveLevelFuzzySystem(RANGES_B, OPTIMIZED_SETS, OPTIMIZED_RULES)


class OptimizedNeuroFuzzyPipeline:
    """Sequential NN -> Optimized Fuzzy pipeline reusing the trained NN and Preprocessor."""

    def __init__(self, preprocessor_path: str, model_path: str):
        self.preprocessor = Preprocessor.load(preprocessor_path)
        self.model = NeuralNetwork.load(model_path)
        self.optimized_fuzzy = build_optimized_hybrid()

    def predict_dataset(self, df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        X, _ = self.preprocessor.transform(df)
        probs = [float(pred[0]) for pred in self.model.predict(X)]

        rows = []
        for idx, (rec, prob) in enumerate(zip(df.to_dict("records"), probs)):
            oldpeak = float(rec["Oldpeak"])
            hr_pct = float(heart_rate_percent(rec["Age"], rec["MaxHR"]))
            opt_score, opt_cat = self.optimized_fuzzy.evaluate({
                "probability": prob,
                "oldpeak": oldpeak,
                "heart_rate": hr_pct,
            })
            rows.append({
                "patient_id": f"{split_name}_{idx:03d}",
                "split": split_name,
                "HeartDisease": int(rec["HeartDisease"]),
                "nn_probability": prob,
                "nn_pred_05": int(prob >= 0.5),
                "nn_pred_opt": int(prob >= FROZEN_NN_OPT_THRESHOLD),
                "oldpeak": oldpeak,
                "heart_rate_percent": hr_pct,
                "opt_hybrid_score": opt_score,
                "opt_hybrid_category": opt_cat,
                "opt_hybrid_pred": int(opt_score >= FROZEN_HYBRID_THRESHOLD),
            })
        return pd.DataFrame(rows)
