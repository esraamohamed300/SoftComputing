# Part 2: Optimized Neuro-Fuzzy Heart Disease Risk & Prediction System

## Final Approved Version: Optimized Neuro-Fuzzy Hybrid (`HYB_20`)

The final approved implementation is **`optimized_neuro_fuzzy.py`** (evaluated by **`evaluate_optimized.py`**). It extends the completed Neural Network (`part2/neural_network/`, `../../heart_model.json`) and preprocessing pipeline (`part2/preprocess.py`, `../../preprocessor.json`) with a 5-category Sequential Neuro-Fuzzy System:

- **Membership Functions (`mf_ruspini_conservative`)**:
  - `probability` (`[0, 1]`): 5-set Ruspini partition (`[0, 0.25, 0.50, 0.75, 1.0]`) that preserves NN probability ranking.
  - `oldpeak` (`[-3, 7]`): `normal [-3,-3,1,2]`, `moderate [1,2,2,3]`, `severe [2,3,7,7]`.
  - `heart_rate` (`heart_rate_percent(Age, MaxHR)` in `[0, 150]`): `low [0,0,65,75]`, `normal [65,75,150,150]`.
- **Rule Base**: **19 Optimized Rules** (`rules_balanced_anchor`), reduced from the original 22 rules by merging `heart_rate` splits when `oldpeak == "normal"` to prevent false-positive risk escalation from low `HR%` alone.
- **Defuzzification**: `weighted_avg_max` over 5 peaks (`Very Low=0`, `Low=25`, `Medium=50`, `High=75`, `Very High=100`).
- **Frozen Binary Threshold**: `31.0231` (selected on Validation by maximizing F1-score; never tuned on Test).

> The original 22 rules and baseline modules (`neuro_fuzzy.py`, `evaluate_neuro_fuzzy.py`) are preserved solely as supporting code and for academic comparison in `docs/original_22_rules.md`.

---

## Protected Components (Unmodified)

- `../../heart.csv`
- `../../preprocessor.json`
- `../../heart_model.json`
- `part2/preprocess.py` (`split_data()`, `Preprocessor`)
- `part2/neural_network/` (`network.py`, `layer.py`, `activations.py`, `__init__.py`)
- `part2/train_nn.py`
- `part2/fuzzy_system.py`

---

## Project Structure (`part2/`)

- **Final Implementation**:
  - `optimized_neuro_fuzzy.py`: Final `HYB_20` Neuro-Fuzzy system & pipeline.
  - `evaluate_optimized.py`: Final evaluation script on the untouched test set (`n=137`) + sensitivity analysis.
  - `optimize_neuro_fuzzy.py`: Reproducible 5-fold CV + Validation grid-search script (55 experiments).
- **Supporting / Shared Base Modules**:
  - `neuro_fuzzy.py`: Shared `FiveLevelFuzzySystem` engine and original Config A / B definitions.
  - `evaluate_neuro_fuzzy.py`: Shared metric & stratification helper functions.
- **Documentation (`docs/`)**:
  - `docs/original_22_rules.md`: Complete documentation of all 22 original rules (English & Egyptian Arabic).
  - `docs/optimized_rules_and_changes.md`: Rule-by-rule changelog, final 19 optimized rules, MF comparison, and threshold report.
- **Final Results (`results/`)**:
  - `results/optimized_patient_predictions.csv`
  - `results/optimized_comparison.csv`
  - `results/optimized_stratification.csv`
  - `results/optimized_evaluation_summary.json`
- **Optimization History (`optimization_history/`)**:
  - `optimization_history/optimization_experiments.csv`
  - `optimization_history/optimization_experiments.json`

---

## How to Run the Final System

1. Install dependencies:
   ```powershell
   pip install scikit-fuzzy scikit-learn pandas numpy scipy
   ```
2. Run the final evaluation from `part2/`:
   ```powershell
   cd part2
   python evaluate_optimized.py
   ```
3. *(Optional)* Re-run the 55-experiment CV + Validation optimization log:
   ```powershell
   cd part2
   python optimize_neuro_fuzzy.py
   ```

---

## Final Test-Set Results (`n = 137`, `76` positive)

| System | Accuracy | Precision | Recall | F1-score | ROC-AUC | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Original NN (`>=0.5`)** | **0.9197** | **0.9114** | 0.9474 | **0.9290** | 0.9521 | **7** | 4 |
| **Optimized NN (`>=0.3102`)** | 0.8905 | 0.8675 | 0.9474 | 0.9057 | 0.9521 | 11 | 4 |
| **Original Hybrid (`>=50.0`)** | 0.8832 | 0.8571 | 0.9474 | 0.9000 | 0.9447 | 12 | 4 |
| **Optimized Hybrid (`HYB_20`, `>=31.02`)** | 0.8905 | 0.8675 | 0.9474 | 0.9057 | **0.9549** | 11 | 4 |

- **Optimized Hybrid vs Original Hybrid**: Improved Accuracy (`+0.73%`), Precision (`+1.04%`), F1 (`+0.57%`), ROC-AUC (`+0.0102`), and reduced False Positives (`11` vs `12`).
- **Optimized Hybrid vs Original NN (`>=0.5`)**: Optimized Hybrid achieves higher continuous **ROC-AUC** (`0.9549` vs `0.9521`) and strong 5-category risk stratification (`4.88% → 95.56%` disease rate, `88.16%` High+Very High capture), while Original NN (`>=0.5`) retains higher binary Accuracy (`0.9197` vs `0.8905`), Precision (`0.9114` vs `0.8675`), and F1 (`0.9290` vs `0.9057`) because the validation-selected `max_f1` threshold (`31.02`) traded `4` extra test FPs for `0` extra TPs.
