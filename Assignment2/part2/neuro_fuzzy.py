"""Sequential Neuro-Fuzzy integration with 5 risk categories (Config A & Config B).

Reuses the completed Preprocessor, NeuralNetwork, and heart_rate_percent()
without modifying any protected files.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import skfuzzy as fuzz

from fuzzy_system import RANGES as BASE_RANGES, SETS as BASE_SETS, heart_rate_percent
from neural_network import NeuralNetwork
from preprocess import Preprocessor

RISK_CATEGORIES = ["Very Low", "Low", "Medium", "High", "Very High"]

PEAKS = {
    "Very Low": 0.0,
    "Low": 25.0,
    "Medium": 50.0,
    "High": 75.0,
    "Very High": 100.0,
}

# Non-overlapping score-to-category boundaries (midpoints between 0, 25, 50, 75, 100)
CATEGORY_BOUNDARIES = [
    (12.5, "Very Low"),
    (37.5, "Low"),
    (62.5, "Medium"),
    (87.5, "High"),
]

PROBABILITY_SETS_5 = {
    "very_low": [0.0, 0.0, 0.15, 0.30],
    "low": [0.15, 0.30, 0.30, 0.45],
    "medium": [0.35, 0.50, 0.50, 0.65],
    "high": [0.55, 0.70, 0.70, 0.85],
    "very_high": [0.70, 0.85, 1.0, 1.0],
}

# Configuration A: Probability Only (1 input -> 5 risk levels)
RANGES_A = {
    "probability": BASE_RANGES["probability"],
}

SETS_A = {
    "probability": PROBABILITY_SETS_5,
}

RULES_A = [
    ({"probability": "very_low"}, "Very Low"),
    ({"probability": "low"}, "Low"),
    ({"probability": "medium"}, "Medium"),
    ({"probability": "high"}, "High"),
    ({"probability": "very_high"}, "Very High"),
]

# Configuration B: Probability + Oldpeak + Heart Rate Percentage (3 inputs -> 5 risk levels)
RANGES_B = {
    "probability": BASE_RANGES["probability"],
    "oldpeak": BASE_RANGES["oldpeak"],
    "heart_rate": BASE_RANGES["heart_rate"],
}

SETS_B = {
    "probability": PROBABILITY_SETS_5,
    "oldpeak": BASE_SETS["oldpeak"],
    "heart_rate": BASE_SETS["heart_rate"],
}

RULES_B = [
    # Probability = very_low
    ({"probability": "very_low", "oldpeak": "normal", "heart_rate": "normal"}, "Very Low"),
    ({"probability": "very_low", "oldpeak": "normal", "heart_rate": "low"}, "Low"),
    ({"probability": "very_low", "oldpeak": "moderate", "heart_rate": "normal"}, "Low"),
    ({"probability": "very_low", "oldpeak": "moderate", "heart_rate": "low"}, "Medium"),
    ({"probability": "very_low", "oldpeak": "severe"}, "Medium"),
    # Probability = low
    ({"probability": "low", "oldpeak": "normal", "heart_rate": "normal"}, "Low"),
    ({"probability": "low", "oldpeak": "normal", "heart_rate": "low"}, "Medium"),
    ({"probability": "low", "oldpeak": "moderate", "heart_rate": "normal"}, "Low"),
    ({"probability": "low", "oldpeak": "moderate", "heart_rate": "low"}, "Medium"),
    ({"probability": "low", "oldpeak": "severe", "heart_rate": "normal"}, "Medium"),
    ({"probability": "low", "oldpeak": "severe", "heart_rate": "low"}, "High"),
    # Probability = medium
    ({"probability": "medium", "oldpeak": "normal", "heart_rate": "normal"}, "Medium"),
    ({"probability": "medium", "oldpeak": "normal", "heart_rate": "low"}, "High"),
    ({"probability": "medium", "oldpeak": "moderate", "heart_rate": "normal"}, "Medium"),
    ({"probability": "medium", "oldpeak": "moderate", "heart_rate": "low"}, "High"),
    ({"probability": "medium", "oldpeak": "severe"}, "High"),
    # Probability = high
    ({"probability": "high", "oldpeak": "normal", "heart_rate": "normal"}, "High"),
    ({"probability": "high", "oldpeak": "normal", "heart_rate": "low"}, "High"),
    ({"probability": "high", "oldpeak": "moderate", "heart_rate": "normal"}, "High"),
    ({"probability": "high", "oldpeak": "moderate", "heart_rate": "low"}, "Very High"),
    ({"probability": "high", "oldpeak": "severe"}, "Very High"),
    # Probability = very_high
    ({"probability": "very_high"}, "Very High"),
]


def score_to_category(score: float) -> str:
    """Map a continuous 0-100 risk score to one of the 5 non-overlapping categories."""
    for upper, category in CATEGORY_BOUNDARIES:
        if score < upper:
            return category
    return "Very High"


class FiveLevelFuzzySystem:
    """5-category fuzzy inference system using skfuzzy trapezoidal MFs and weighted-average defuzzification."""

    def __init__(self, ranges: dict, sets: dict, rules: list):
        self.ranges = ranges
        self.sets = sets
        self.rules = rules
        # Precompute membership arrays for efficiency and determinism
        self._mfs = {
            name: {
                label: fuzz.trapmf(self.ranges[name], points)
                for label, points in label_map.items()
            }
            for name, label_map in self.sets.items()
        }

    def fuzzify(self, inputs: dict[str, float]) -> dict[str, dict[str, float]]:
        """Clip inputs to their universe of discourse and compute membership degrees."""
        degrees: dict[str, dict[str, float]] = {}
        for name, value in inputs.items():
            x = self.ranges[name]
            clipped = float(np.clip(value, x[0], x[-1]))
            degrees[name] = {
                label: float(fuzz.interp_membership(x, mf, clipped))
                for label, mf in self._mfs[name].items()
            }
        return degrees

    def apply_rules(self, degrees: dict[str, dict[str, float]]) -> dict[str, float]:
        """Evaluate rules with AND=min and aggregate same-consequent rules with OR=max."""
        strengths = {cat: 0.0 for cat in RISK_CATEGORIES}
        for conditions, level in self.rules:
            strength = min(degrees[name][label] for name, label in conditions.items())
            if strength > strengths[level]:
                strengths[level] = strength
        return strengths

    def defuzzify(self, strengths: dict[str, float]) -> float:
        """Weighted average over the 5 representative output peaks."""
        total = sum(strengths.values())
        if total == 0.0:
            raise ValueError(f"No fuzzy rule was activated; strengths={strengths}")
        return sum(strengths[cat] * PEAKS[cat] for cat in RISK_CATEGORIES) / total

    def evaluate(self, inputs: dict[str, float]) -> tuple[float, str]:
        """Return (continuous risk score in [0, 100], 5-level risk category)."""
        degrees = self.fuzzify(inputs)
        strengths = self.apply_rules(degrees)
        score = self.defuzzify(strengths)
        return score, score_to_category(score)


def build_config_a() -> FiveLevelFuzzySystem:
    """Create Configuration A (NN Probability only)."""
    return FiveLevelFuzzySystem(RANGES_A, SETS_A, RULES_A)


def build_config_b() -> FiveLevelFuzzySystem:
    """Create Configuration B (NN Probability + Oldpeak + Heart Rate %)."""
    return FiveLevelFuzzySystem(RANGES_B, SETS_B, RULES_B)


class NeuroFuzzyPipeline:
    """Sequential NN -> Fuzzy pipeline reusing the trained NN and Preprocessor."""

    def __init__(self, preprocessor_path: str, model_path: str):
        self.preprocessor = Preprocessor.load(preprocessor_path)
        self.model = NeuralNetwork.load(model_path)
        self.config_a = build_config_a()
        self.config_b = build_config_b()

    def predict_dataset(self, df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        """Run preprocessing, NN inference, Config A, and Config B on a split DataFrame.

        Note: HeartDisease is never passed to the NN or Fuzzy systems; it is only
        copied into the output table for downstream evaluation.
        """
        X, _ = self.preprocessor.transform(df)
        probs = [float(pred[0]) for pred in self.model.predict(X)]

        rows = []
        records = df.to_dict("records")
        for idx, (rec, prob) in enumerate(zip(records, probs)):
            oldpeak = float(rec["Oldpeak"])
            hr_pct = float(heart_rate_percent(rec["Age"], rec["MaxHR"]))

            score_a, cat_a = self.config_a.evaluate({"probability": prob})
            score_b, cat_b = self.config_b.evaluate({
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
                "oldpeak": oldpeak,
                "heart_rate_percent": hr_pct,
                "config_a_score": score_a,
                "config_a_category": cat_a,
                "config_b_score": score_b,
                "config_b_category": cat_b,
            })

        return pd.DataFrame(rows)
