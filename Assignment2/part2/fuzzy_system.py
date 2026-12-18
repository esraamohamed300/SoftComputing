"""Step 5: fuzzy risk system, built with the scikit-fuzzy library."""
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


def heart_rate_percent(age, max_hr):
    """Heart rate reached, as a % of the expected maximum (220 - age)."""
    return max_hr / (220 - age) * 100


class HeartRiskFuzzy:

    def __init__(self):
        # 1. Variables and the range of values each one can take
        self.probability = ctrl.Antecedent(np.linspace(0, 1, 101), "probability")
        self.oldpeak = ctrl.Antecedent(np.linspace(-3, 7, 101), "oldpeak")
        self.heart_rate = ctrl.Antecedent(np.linspace(0, 150, 151), "heart_rate")
        self.risk = ctrl.Consequent(np.linspace(0, 100, 101), "risk",
                                    defuzzify_method="centroid")

        self._define_sets()
        self.system = ctrl.ControlSystem(self._define_rules())

    def _define_sets(self):
        """2. Membership functions: trapmf = trapezoid, trimf = triangle."""
        p, o, h, r = self.probability, self.oldpeak, self.heart_rate, self.risk

        p["low"] = fuzz.trapmf(p.universe, [0, 0, 0.3, 0.5])
        p["medium"] = fuzz.trimf(p.universe, [0.3, 0.5, 0.7])
        p["high"] = fuzz.trapmf(p.universe, [0.5, 0.7, 1, 1])

        o["normal"] = fuzz.trapmf(o.universe, [-3, -3, 0.5, 1.5])
        o["moderate"] = fuzz.trimf(o.universe, [0.5, 1.5, 2.5])
        o["severe"] = fuzz.trapmf(o.universe, [1.5, 2.5, 7, 7])

        h["low"] = fuzz.trapmf(h.universe, [0, 0, 80, 90])
        h["normal"] = fuzz.trapmf(h.universe, [80, 90, 150, 150])

        r["Low"] = fuzz.trimf(r.universe, [0, 0, 50])
        r["Medium"] = fuzz.trimf(r.universe, [0, 50, 100])
        r["High"] = fuzz.trimf(r.universe, [50, 100, 100])

    def _define_rules(self):
        """3. Rules: & = AND (min), | = OR (max), ~ = NOT (1 - x)."""
        p, o, h, r = self.probability, self.oldpeak, self.heart_rate, self.risk
        return [
            ctrl.Rule(p["low"] & o["normal"], r["Low"]),
            ctrl.Rule(p["low"] & o["moderate"] & h["normal"], r["Low"]),
            ctrl.Rule(p["low"] & o["moderate"] & h["low"], r["Medium"]),
            ctrl.Rule(p["low"] & o["severe"], r["Medium"]),
            ctrl.Rule(p["medium"] & ~o["severe"] & h["normal"], r["Medium"]),
            ctrl.Rule(p["medium"] & h["low"], r["High"]),
            ctrl.Rule(p["medium"] & o["severe"], r["High"]),
            ctrl.Rule(p["high"], r["High"]),
        ]

    def evaluate(self, probability, oldpeak, heart_rate):
        """4. Real values -> (risk score from 0 to 100, risk level)."""
        simulation = ctrl.ControlSystemSimulation(self.system)
        simulation.input["probability"] = probability
        simulation.input["oldpeak"] = oldpeak
        simulation.input["heart_rate"] = heart_rate
        simulation.compute()             # fuzzify, apply rules, defuzzify
        score = float(simulation.output["risk"])
        return score, self.level(score)

    @staticmethod
    def level(score):
        # 25 and 75 are where the neighbouring risk sets cross
        if score < 25:
            return "Low"
        if score <= 75:
            return "Medium"
        return "High"


def main():
    fuzzy = HeartRiskFuzzy()
    examples = [("A", 0.10, 0.0, 95), ("B", 0.10, 3.0, 95),
                ("C", 0.50, 0.0, 95), ("D", 0.50, 0.0, 70),
                ("E", 0.60, 1.0, 84), ("F", 0.90, 2.0, 75)]
    print("     prob  oldpeak  HR% | score  level")
    for name, probability, oldpeak, rate in examples:
        score, level = fuzzy.evaluate(probability, oldpeak, rate)
        print(f"{name}   {probability:>5}  {oldpeak:>7}  {rate:>3} | {score:>5.1f}  {level}")


if __name__ == "__main__":
    main()