"""Step 5: fuzzy risk system.
Fuzzification uses scikit-fuzzy. Rules use AND = min, OR = max.
Defuzzification uses the weighted average method."""
import numpy as np
import skfuzzy as fuzz

# 1. Range of values for each input
RANGES = {
    "probability": np.linspace(0, 1, 101),
    "oldpeak": np.linspace(-3, 7, 101),
    "heart_rate": np.linspace(0, 150, 151),
}

# 2. Fuzzy sets: trapezoids [a, b, c, d] (a triangle has b = c)
SETS = {
    "probability": {"low": [0, 0, 0.3, 0.5],
                    "medium": [0.3, 0.5, 0.5, 0.7],
                    "high": [0.5, 0.7, 1, 1]},
    "oldpeak": {"normal": [-3, -3, 0.5, 1.5],
                "moderate": [0.5, 1.5, 1.5, 2.5],
                "severe": [1.5, 2.5, 7, 7]},
    "heart_rate": {"low": [0, 0, 80, 90],
                   "normal": [80, 90, 150, 150]},
}

# 3. Rules: IF all the conditions are true (AND) THEN risk level
RULES = [
    ({"probability": "low", "oldpeak": "normal"}, "Low"),
    ({"probability": "low", "oldpeak": "moderate", "heart_rate": "normal"}, "Low"),
    ({"probability": "low", "oldpeak": "moderate", "heart_rate": "low"}, "Medium"),
    ({"probability": "low", "oldpeak": "severe"}, "Medium"),
    ({"probability": "medium", "oldpeak": "normal", "heart_rate": "normal"}, "Medium"),
    ({"probability": "medium", "oldpeak": "moderate", "heart_rate": "normal"}, "Medium"),
    ({"probability": "medium", "oldpeak": "severe"}, "High"),
    ({"probability": "medium", "heart_rate": "low"}, "High"),
    ({"probability": "high"}, "High"),
]

# 4. Peak (representative score) of each output level
PEAKS = {"Low": 0, "Medium": 50, "High": 100}


def heart_rate_percent(age, max_hr):
    """Heart rate reached, as a % of the expected maximum (220 - age)."""
    return max_hr / (220 - age) * 100


class FuzzySystem:

    def fuzzify(self, inputs):
        """Real values -> membership degree in every fuzzy set."""
        degrees = {}
        for name, value in inputs.items():
            x = RANGES[name]
            value = np.clip(value, x[0], x[-1])        # keep it inside the range
            degrees[name] = {
                label: float(fuzz.interp_membership(x, fuzz.trapmf(x, points), value))
                for label, points in SETS[name].items()
            }
        return degrees

    def apply_rules(self, degrees):
        """Rule strength = min of its conditions. Same output -> keep the max."""
        strengths = {"Low": 0.0, "Medium": 0.0, "High": 0.0}
        for conditions, level in RULES:
            strength = min(degrees[name][label] for name, label in conditions.items())
            strengths[level] = max(strengths[level], strength)
        return strengths

    def defuzzify(self, strengths):
        """Weighted average = sum(strength * peak) / sum(strength)."""
        total = sum(strengths.values())
        if total == 0:
            raise ValueError("No rule was activated")
        return sum(strengths[level] * PEAKS[level] for level in strengths) / total

    def evaluate(self, probability, oldpeak, heart_rate):
        """Real values -> (risk score from 0 to 100, risk level)."""
        degrees = self.fuzzify({"probability": probability, "oldpeak": oldpeak,
                                "heart_rate": heart_rate})
        score = self.defuzzify(self.apply_rules(degrees))
        if score < 25:              # halfway between the peaks 0 and 50
            return score, "Low"
        if score <= 75:             # halfway between the peaks 50 and 100
            return score, "Medium"
        return score, "High"


def main():
    fuzzy = FuzzySystem()
    examples = [("A", 0.10, 0.0, 95), ("B", 0.10, 3.0, 95),
                ("C", 0.50, 0.0, 95), ("D", 0.50, 0.0, 70),
                ("E", 0.60, 1.0, 84), ("F", 0.90, 2.0, 75)]
    print("     prob  oldpeak  HR% | score  level")
    for name, probability, oldpeak, rate in examples:
        score, level = fuzzy.evaluate(probability, oldpeak, rate)
        print(f"{name}   {probability:>5}  {oldpeak:>7}  {rate:>3} | {score:>5.1f}  {level}")

    print("\nPatient E, step by step")
    degrees = fuzzy.fuzzify({"probability": 0.6, "oldpeak": 1.0, "heart_rate": 84})
    print("1. Fuzzify:")
    for name, values in degrees.items():
        print("  ", name, {label: round(v, 2) for label, v in values.items()})
    strengths = fuzzy.apply_rules(degrees)
    print("2. Rules:    ", {level: round(s, 2) for level, s in strengths.items()})
    print("3. Defuzzify:", round(fuzzy.defuzzify(strengths), 1))


if __name__ == "__main__":
    main()