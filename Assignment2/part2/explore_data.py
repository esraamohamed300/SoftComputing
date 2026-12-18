"""Step 1: explore the heart disease dataset. Nothing is changed or saved here."""
import pandas as pd

TARGET = "HeartDisease"
NUMERIC = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
CATEGORICAL = ["Sex", "ChestPainType", "FastingBS", "RestingECG",
               "ExerciseAngina", "ST_Slope"]

data = pd.read_csv("heart.csv")

# 1. Size and quality
print("Rows, columns:", data.shape)
print("Empty cells:", data.isna().sum().sum())
print("Duplicate rows:", data.duplicated().sum())

# 2. Class balance (0 = healthy, 1 = heart disease)
print("\nClass counts:")
print(data[TARGET].value_counts())

# 3. Range of each numeric column
print("\nNumeric columns:")
print(data[NUMERIC].describe().loc[["min", "mean", "50%", "max"]].round(1))

# 4. Impossible zeros: a living patient cannot have 0 here
print("\nImpossible zeros:")
for column in ["RestingBP", "Cholesterol"]:
    print(column, "=", (data[column] == 0).sum())

# 5. Disease rate with and without a missing cholesterol value
missing = data["Cholesterol"] == 0
print("\nDisease rate, cholesterol missing:", round(data[missing][TARGET].mean(), 2))
print("Disease rate, cholesterol known:  ", round(data[~missing][TARGET].mean(), 2))

# 6. Negative Oldpeak values (they affect the fuzzy sets later)
print("\nNegative Oldpeak values:", (data["Oldpeak"] < 0).sum())

# 7. Disease rate for each category
for column in CATEGORICAL:
    print()
    print(data.groupby(column)[TARGET].agg(patients="count", disease_rate="mean").round(2))

# 8. Average of each numeric column for healthy (0) and sick (1) patients
print("\nAverage per class:")
print(data.groupby(TARGET)[NUMERIC].mean().round(1))