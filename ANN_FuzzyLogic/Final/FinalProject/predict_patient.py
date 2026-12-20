
import argparse
import random

import pandas as pd

from neural_network import NeuralNetwork
from neuro_fuzzy import RULES_B, build_config_a, build_config_b, heart_rate_percent
from paths import HEART_CSV, MODEL_JSON, PREPROCESSOR_JSON
from preprocess import Preprocessor

# field name, "number" or the allowed values, default
FIELDS = [
    ("Age", "number", 58),
    ("Sex", ["F", "M"], "M"),
    ("ChestPainType", ["ASY", "ATA", "NAP", "TA"], "ASY"),
    ("RestingBP", "number", 140),
    ("Cholesterol", "number", 230),
    ("FastingBS", [0, 1], 0),
    ("RestingECG", ["LVH", "Normal", "ST"], "Normal"),
    ("MaxHR", "number", 110),
    ("ExerciseAngina", ["N", "Y"], "Y"),
    ("Oldpeak", "number", 2.0),
    ("ST_Slope", ["Down", "Flat", "Up"], "Flat"),
]


def ask_patient(data):
  
    print("Enter the patient's values (press Enter to keep the value in [ ]).\n")
    patient = {}
    for name, kind, default in FIELDS:
        if kind == "number":
            low, high = data[name].min(), data[name].max()
            hint = f"{low:g} to {high:g} in the dataset"
        else:
            hint = " / ".join(str(option) for option in kind)

        while True:
            text = input(f"{name} ({hint}) [{default}]: ").strip()
            if not text:
                patient[name] = default
                break
            if kind == "number":
                try:
                    value = float(text)
                except ValueError:
                    print("  Please enter a number.")
                    continue
                if value < 0 and name != "Oldpeak" or (name == "Age" and not 0 < value < 120):
                    print("  That value is not valid.")
                    continue
                if not low <= value <= high:
                    print(f"  Note: outside the range the network was trained on "
                          f"({low:g} to {high:g}), so the result may be unreliable.")
                patient[name] = value if name == "Oldpeak" else int(value)
                break
            match = [o for o in kind if str(o).lower() == text.lower()]
            if match:
                patient[name] = match[0]
                break
            print("  Choose one of:", ", ".join(str(o) for o in kind))
    return patient


def assess(patient):
    preprocessor = Preprocessor.load(PREPROCESSOR_JSON)
    network = NeuralNetwork.load(MODEL_JSON)
    config_a, config_b = build_config_a(), build_config_b()

    # Stage 1: neural network -> probability of heart disease
    x = preprocessor.transform_patient(patient)
    probability = network.predict([x])[0][0]

    # Stage 2: fuzzy systems -> risk score and level
    inputs_b = {"probability": probability,
                "oldpeak": float(patient["Oldpeak"]),
                "heart_rate": heart_rate_percent(patient["Age"], patient["MaxHR"])}
    score_a, level_a = config_a.evaluate({"probability": probability})
    score_b, level_b = config_b.evaluate(inputs_b)
    degrees = config_b.fuzzify(inputs_b)

    print(f"\nStage 1 - NN probability of heart disease: {probability:.1%}")
    print("NN decision (threshold 0.5):",
          "Heart disease" if probability >= 0.5 else "No heart disease")
    print(f"Inputs to Config B: oldpeak = {inputs_b['oldpeak']}, "
          f"heart rate = {inputs_b['heart_rate']:.1f}% of expected maximum")

    print("\nStage 2 - Config B memberships and rules that fired")
    for name, sets in degrees.items():
        print(f"  {name:<12}", {k: round(v, 2) for k, v in sets.items() if v > 0})
    for conditions, result in RULES_B:
        strength = min(degrees[n][label] for n, label in conditions.items())
        if strength > 0:
            text = " AND ".join(f"{n} is {label}" for n, label in conditions.items())
            print(f"    {strength:.2f}  IF {text} THEN {result}")

    print(f"\nConfig A: score {score_a:.1f} / 100 -> {level_a} risk")
    print(f"Config B: score {score_b:.1f} / 100 -> {level_b} risk")


def main():
    parser = argparse.ArgumentParser(description="Heart disease risk for one patient")
    parser.add_argument("--sample", action="store_true",
                        help="use a random patient from the dataset instead of typing one")
    parser.add_argument("--seed", type=int, help="make --sample repeatable")
    args = parser.parse_args()

    data = pd.read_csv(HEART_CSV)
    if args.sample:
        record = random.Random(args.seed).choice(data.to_dict("records"))
        actual = record.pop("HeartDisease")
        patient = record
        print("Random patient from the dataset:", patient)
        print("Actual diagnosis in the dataset:", "Heart disease" if actual else "No heart disease")
    else:
        patient = ask_patient(data)
    assess(patient)


if __name__ == "__main__":
    main()
