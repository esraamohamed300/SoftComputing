"""Steps 2 and 3: split the data, then turn patients into numbers for the NN."""
import json

import pandas as pd

TARGET = "HeartDisease"
NUMERIC = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
ZERO_IS_MISSING = ["RestingBP", "Cholesterol"]
BINARY = {"Sex": {"F": 0, "M": 1},
          "FastingBS": {0: 0, 1: 1},
          "ExerciseAngina": {"N": 0, "Y": 1}}
ONE_HOT = {"ChestPainType": ["ASY", "ATA", "NAP", "TA"],
           "RestingECG": ["LVH", "Normal", "ST"],
           "ST_Slope": ["Down", "Flat", "Up"]}


def split_data(data, train=0.70, validation=0.15, seed=42):
    """Split into train / validation / test with the same sick ratio in each."""
    parts = [[], [], []]
    for _, group in data.groupby(TARGET):            # healthy, then sick
        group = group.sample(frac=1, random_state=seed)   # shuffle
        a = round(len(group) * train)
        b = a + round(len(group) * validation)
        parts[0].append(group[:a])
        parts[1].append(group[a:b])
        parts[2].append(group[b:])
    return [pd.concat(part).reset_index(drop=True) for part in parts]


class Preprocessor:
    """Learns medians, means and stds from the training set, then applies them."""

    def fit(self, train):
        self.medians, self.means, self.stds = {}, {}, {}
        for column in NUMERIC:
            values = train[column]
            if column in ZERO_IS_MISSING:
                self.medians[column] = float(values[values != 0].median())
                values = values.replace(0, self.medians[column])
            self.means[column] = float(values.mean())
            self.stds[column] = float(values.std())
        return self

    def transform_patient(self, patient):
        """One patient (a dict of raw values) -> a list of 18 numbers."""
        row = []
        for column in NUMERIC:
            value = patient[column]
            if column in ZERO_IS_MISSING and value == 0:
                value = self.medians[column]
            row.append(float((value - self.means[column]) / self.stds[column]))
        for column, codes in BINARY.items():
            row.append(codes[patient[column]])
        for column, categories in ONE_HOT.items():
            if patient[column] not in categories:
                raise ValueError(f"{column} must be one of {categories}")
            row.extend(int(patient[column] == c) for c in categories)
        return row

    def transform(self, data):
        """A whole table -> X and Y in the format the NN expects."""
        X = [self.transform_patient(p) for p in data.to_dict("records")]
        Y = [[int(y)] for y in data[TARGET]]
        return X, Y

    def save(self, path):
        with open(path, "w") as f:
            json.dump(vars(self), f, indent=2)

    @classmethod
    def load(cls, path):
        preprocessor = cls()
        with open(path) as f:
            vars(preprocessor).update(json.load(f))
        return preprocessor


def main():
    data = pd.read_csv("heart.csv")
    train, validation, test = split_data(data)
    preprocessor = Preprocessor().fit(train)         # training set only

    for name, part in [("Train", train), ("Validation", validation), ("Test", test)]:
        X, Y = preprocessor.transform(part)
        print(f"{name:<11} patients: {len(X):<4} inputs: {len(X[0])}  "
              f"sick: {part[TARGET].mean():.1%}")

    print("\nMedians used for zeros:", preprocessor.medians)
    X, Y = preprocessor.transform(train)
    print("\nFirst patient, raw:\n", train.iloc[0].to_dict())
    print("First patient, for the NN:\n", [round(x, 2) for x in X[0]], "->", Y[0])

    preprocessor.save("preprocessor.json")


if __name__ == "__main__":
    main()