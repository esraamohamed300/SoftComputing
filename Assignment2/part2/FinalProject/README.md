# Heart Disease Detection: Neural Network + Five-Level Neuro-Fuzzy System

A sequential hybrid system. A neural network written from scratch estimates the
probability of heart disease; a fuzzy system then turns that probability (and,
in Config B, two clinical measurements) into one of five risk levels:
**Very Low, Low, Medium, High, Very High**.

```
raw patient -> Preprocessor -> Neural Network -> probability -> Fuzzy system -> risk score (0-100) + risk level
```

## Project structure

```
part2/
├── neural_network/        Part 1: NN from scratch (activations, layer, network)
├── DataSet/
│   ├── heart.csv          918 patients, 11 features + HeartDisease
│   ├── preprocessor.json  fitted on the training split only
│   └── heart_model.json   trained network (18-4-1, sigmoid)
├── paths.py               all file locations
├── explore_data.py        Step 1: dataset exploration
├── preprocess.py          Steps 2-3: split 70/15/15 (stratified), scaling, encoding
├── train_nn.py            Step 4: small hyperparameter grid on the validation set
├── neuro_fuzzy.py         Config A and Config B + the NN -> fuzzy pipeline
├── evaluate_neuro_fuzzy.py  Evaluation of the four systems on the test split
├── predict_patient.py     Demo: one patient in, risk assessment out
├── docs/original_22_rules.md  The 22 rules of Config B, explained one by one
├── results/               Output of evaluate_neuro_fuzzy.py
└── requirements.txt
```

## Fuzzy configurations

| | Inputs | Rules | Output |
|---|---|---|---|
| **Config A** | NN probability | 5 | 5 risk levels |
| **Config B** | NN probability, Oldpeak, heart rate % (`MaxHR / (220 - Age)`) | 22 | 5 risk levels |

Both use trapezoidal membership functions (scikit-fuzzy), AND = min, OR (same
consequent) = max, and weighted-average defuzzification over the peaks
0 / 25 / 50 / 75 / 100. The score is mapped to a level with the cut-offs
12.5 / 37.5 / 62.5 / 87.5.

## How to run

```
pip install -r requirements.txt
python explore_data.py          # optional: look at the data
python train_nn.py              # optional: retrains and OVERWRITES DataSet/heart_model.json
python evaluate_neuro_fuzzy.py  # evaluation, writes results/
python predict_patient.py       # single-patient demo
```

All scripts can be run from any folder. A trained model is already included, so
`train_nn.py` is not needed for evaluation.

## Evaluation

Four systems are compared on the same held-out **test split (137 patients, 76 with
heart disease)** with the same preprocessing. Nothing is tuned on the test set.

1. **Original NN:** decision at probability >= 0.5.
2. **Baseline (no fuzzy logic):** the NN probability x 100 split directly into the
   five levels using the same cut-offs as the fuzzy output.
3. **Config A.**
4. **Config B.**

For the three five-level systems the binary decision is a fixed rule: **High or
Very High = heart disease predicted**. ROC-AUC uses each system's continuous score.

### Classification metrics (test)

| System | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original NN (>= 0.5) | 0.9197 | 0.9114 | 0.9474 | 0.9290 | 0.9521 | 54 | 7 | 4 | 72 |
| Baseline, 5 levels | 0.8832 | 0.9167 | 0.8684 | 0.8919 | 0.9521 | 55 | 6 | 10 | 66 |
| Config A | 0.8905 | 0.9178 | 0.8816 | 0.8993 | 0.9483 | 55 | 6 | 9 | 67 |
| Config B | 0.9051 | 0.9091 | 0.9211 | 0.9150 | 0.9447 | 54 | 7 | 6 | 70 |

### Risk category distribution and actual disease rate (test)

| Level | Baseline: patients (disease rate) | Config A | Config B |
|---|---|---|---|
| Very Low | 41 (4.88%) | 50 (6.00%) | 29 (6.90%) |
| Low | 15 (13.33%) | 6 (16.67%) | 21 (9.52%) |
| Medium | 9 (66.67%) | 8 (62.50%) | 10 (20.00%) |
| High | 30 (86.67%) | 16 (75.00%) | 14 (71.43%) |
| Very High | 42 (95.24%) | 57 (96.49%) | 63 (95.24%) |

Full tables, capture rates and per-patient predictions are in `results/`.

### Reading the results

- The plain NN has the best accuracy and F1. The five-level systems trade some
  accuracy for a graded, explainable risk level.
- Config B misses fewer sick patients than the baseline and Config A (6 false
  negatives vs 10 and 9) and has the best F1 of the five-level systems. Its AUC is
  slightly lower, because the rules add information beyond the probability.
- In every system the disease rate rises with the risk level. Several levels hold
  few patients (6 to 21), so those rates are noisy. The test set is small and
  differences of one or two patients should not be over-interpreted.
- This is a student project on a public dataset, not a diagnostic tool.

## Notes

- The dataset is the public heart failure prediction dataset (918 patients,
  Cholesterol and RestingBP zeros are treated as missing).
- `scikit-fuzzy` is used for the fuzzy part only. The neural network uses no
  external library. `scikit-learn` is used only to compute evaluation metrics.
