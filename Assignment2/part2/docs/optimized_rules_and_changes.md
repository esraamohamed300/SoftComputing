# Optimized Fuzzy Rules, Rule Changes, Membership Functions & Threshold Report

## 1. Membership Function Changes (`mf_orig` → `mf_ruspini_conservative`)

| Variable | Original (`mf_orig`) | Optimized (`mf_ruspini_conservative`) | Reason & Effect |
|---|---|---|---|
| **NN Probability** (`[0, 1]`) | `very_low: [0,0,0.15,0.30]`, `low: [0.15,0.30,0.30,0.45]`, `medium: [0.35,0.50,0.50,0.65]`, `high: [0.55,0.70,0.70,0.85]`, `very_high: [0.70,0.85,1,1]` | **Ruspini 5-set partition**: `very_low: [0,0,0,0.25]`, `low: [0,0.25,0.25,0.50]`, `medium: [0.25,0.50,0.50,0.75]`, `high: [0.50,0.75,0.75,1.0]`, `very_high: [0.75,1,1,1]` | Removes flat plateaus (`[0..0.15]`, `[0.85..1.0]`) and coverage gaps; adjacent memberships sum to 1 everywhere, preserving NN probability ranking (`0 -> 100` linear baseline). |
| **Oldpeak** (`[-3, 7]`) | `normal: [-3,-3,0.5,1.5]`, `moderate: [0.5,1.5,1.5,2.5]`, `severe: [1.5,2.5,7,7]` | `normal: [-3,-3,1.0,2.0]`, `moderate: [1.0,2.0,2.0,3.0]`, `severe: [2.0,3.0,7,7]` | Prevents mild ST depression (`0.5–1.5`) from triggering `moderate`/`severe` escalation. |
| **Heart Rate %** (`[0, 150]`) | `low: [0,0,80,90]`, `normal: [80,90,150,150]` | `low: [0,0,65,75]`, `normal: [65,75,150,150]` | Avoids penalizing patients with `HR%` in `75–90%` who do not have chronotropic incompetence. |

---

## 2. Rule-by-Rule Changes (Original 22 Rules → Optimized 19 Rules)

The rule count changed from **22** to **19** because when `oldpeak == "normal"`, the NN probability already accounts for resting/mild exercise features, so separate `heart_rate == "normal"` vs `heart_rate == "low"` branches were merged into single `oldpeak == "normal"` rules (eliminating unnecessary `HR%` false-positive escalations).

| Original Rule(s) | Modified Rule | Reason for Modification | Validation Effect |
|---|---|---|---|
| **Rule 1 & Rule 2**: `very_low + normal + normal -> Very Low`; `very_low + normal + low -> Low` | **Opt Rule 1**: `very_low + normal -> Very Low` | Low `HR%` alone with normal Oldpeak and very low NN prob should not escalate risk. | Reduced unnecessary upward drift in low-risk patients. |
| **Rule 3**: `very_low + moderate + normal -> Low` | **Opt Rule 2**: `very_low + moderate + normal -> Very Low` | Moderate Oldpeak with normal HR and very low NN prob stays Very Low. | Preserved NN specificity on healthy patients. |
| **Rule 4**: `very_low + moderate + low -> Medium` | **Opt Rule 3**: `very_low + moderate + low -> Low` | Escalating from Very Low to Medium (+50 pts) was too aggressive. | Lowered false-positive pressure on `val`. |
| **Rule 5**: `very_low + severe -> Medium` | **Opt Rules 4 & 5**: `very_low + severe + normal -> Low`; `very_low + severe + low -> Medium` | Distinguishes isolated severe Oldpeak (`Low`) from severe Oldpeak + low HR (`Medium`). | Improved ranking resolution (`val_auc` `0.8964 -> 0.9315`). |
| **Rule 6 & Rule 7**: `low + normal + normal -> Low`; `low + normal + low -> Medium` | **Opt Rule 6**: `low + normal -> Low` | Eliminates Rule 7, which pushed `val_004` (`prob=0.307, oldpeak=0`) to `50.0` (False Positive). | Directly fixed false positives in `low` NN probability patients. |
| **Rules 8–11**: `low + moderate/severe` | **Opt Rules 7–10**: Unchanged in logic (`Low`, `Medium`, `Medium`, `High`) | Already balanced when paired with stricter `mf_ruspini_conservative` boundaries. | Maintained sensitivity for true abnormal exercise tests. |
| **Rule 12 & Rule 13**: `medium + normal + normal -> Medium`; `medium + normal + low -> High` | **Opt Rule 11**: `medium + normal -> Medium` | Eliminates Rule 13, which pushed `val_015` (`prob=0.477, oldpeak=0`) to `75.0` (False Positive). | Fixed borderline false positives while keeping `Medium` (`50.0`). |
| **Rules 14–16**: `medium + moderate/severe` | **Opt Rules 12–14**: Unchanged (`Medium`, `High`, `High`) | Retains escalation when `medium` NN prob is paired with abnormal Oldpeak/HR. | Preserved high validation recall (`0.9342`). |
| **Rule 17 & Rule 18**: `high + normal + normal -> High`; `high + normal + low -> High` | **Opt Rule 15**: Merged into `high + normal -> High` | Same consequent (`High`); merged for conciseness. | Identical behavior, cleaner rule base. |
| **Rules 19–22**: `high + moderate/severe`, `very_high` | **Opt Rules 16–19**: Unchanged (`High`, `Very High`, `Very High`, `Very High`) | Preserves high/very-high risk detection. | Maintained `val_fn = 5` (lowest FN count). |

---

## 3. Complete Final Optimized Rule Base (19 Rules, `HYB_20`)

All rules use `AND = min`, `OR = max` (aggregation), and `Weight = 1.0`.

1. `IF probability == "very_low" AND oldpeak == "normal" THEN Very Low`
   - *EN*: Very low NN probability with normal Oldpeak gives Very Low risk.
   - *AR*: لو احتمال الشبكة العصبية قليل جداً والـ Oldpeak طبيعي، الخطر قليل جداً.
2. `IF probability == "very_low" AND oldpeak == "moderate" AND heart_rate == "normal" THEN Very Low`
   - *EN*: Very low NN probability with moderate Oldpeak and normal HR remains Very Low.
   - *AR*: لو احتمال المرض قليل جداً والـ Oldpeak متوسط وضربات القلب طبيعية، الخطر بيفضل قليل جداً.
3. `IF probability == "very_low" AND oldpeak == "moderate" AND heart_rate == "low" THEN Low`
   - *EN*: Very low NN probability with both moderate Oldpeak and low HR raises risk slightly to Low.
   - *AR*: لو احتمال المرض قليل جداً مع Oldpeak متوسط وضربات قلب قليلة، الخطر بيزيد درجة واحدة لقليل.
4. `IF probability == "very_low" AND oldpeak == "severe" AND heart_rate == "normal" THEN Low`
   - *EN*: Very low NN probability with severe Oldpeak but normal HR gives Low risk.
   - *AR*: لو احتمال المرض قليل جداً مع Oldpeak شديد وضربات قلب طبيعية، الخطر بيبقى قليل.
5. `IF probability == "very_low" AND oldpeak == "severe" AND heart_rate == "low" THEN Medium`
   - *EN*: Very low NN probability with severe Oldpeak and low HR escalates risk to Medium.
   - *AR*: لو احتمال المرض قليل جداً مع Oldpeak شديد وضربات قلب قليلة، الخطر بيعلى لمتوسط.
6. `IF probability == "low" AND oldpeak == "normal" THEN Low`
   - *EN*: Low NN probability with normal Oldpeak stays Low regardless of HR.
   - *AR*: لو احتمال المرض قليل والـ Oldpeak طبيعي، الخطر بيفضل قليل بغض النظر عن ضربات القلب.
7. `IF probability == "low" AND oldpeak == "moderate" AND heart_rate == "normal" THEN Low`
   - *EN*: Low NN probability with moderate Oldpeak and normal HR stays Low.
   - *AR*: لو احتمال المرض قليل والـ Oldpeak متوسط وضربات القلب طبيعية، الخطر بيفضل قليل.
8. `IF probability == "low" AND oldpeak == "moderate" AND heart_rate == "low" THEN Medium`
   - *EN*: Low NN probability with moderate Oldpeak and low HR moves to Medium.
   - *AR*: لو احتمال المرض قليل مع Oldpeak متوسط وضربات قلب قليلة، الخطر بيبقى متوسط.
9. `IF probability == "low" AND oldpeak == "severe" AND heart_rate == "normal" THEN Medium`
   - *EN*: Low NN probability with severe Oldpeak and normal HR moves to Medium.
   - *AR*: لو احتمال المرض قليل مع Oldpeak شديد وضربات قلب طبيعية، الخطر بيبقى متوسط.
10. `IF probability == "low" AND oldpeak == "severe" AND heart_rate == "low" THEN High`
    - *EN*: Low NN probability with both severe Oldpeak and low HR escalates to High.
    - *AR*: لو احتمال المرض قليل مع Oldpeak شديد وضربات قلب قليلة، الخطر بيعلى لعالي.
11. `IF probability == "medium" AND oldpeak == "normal" THEN Medium`
    - *EN*: Medium NN probability with normal Oldpeak stays Medium regardless of HR.
    - *AR*: لو احتمال المرض متوسط والـ Oldpeak طبيعي، الخطر بيفضل متوسط بغض النظر عن ضربات القلب.
12. `IF probability == "medium" AND oldpeak == "moderate" AND heart_rate == "normal" THEN Medium`
    - *EN*: Medium NN probability with moderate Oldpeak and normal HR stays Medium.
    - *AR*: لو احتمال المرض متوسط مع Oldpeak متوسط وضربات قلب طبيعية، الخطر بيفضل متوسط.
13. `IF probability == "medium" AND oldpeak == "moderate" AND heart_rate == "low" THEN High`
    - *EN*: Medium NN probability with moderate Oldpeak and low HR escalates to High.
    - *AR*: لو احتمال المرض متوسط مع Oldpeak متوسط وضربات قلب قليلة، الخطر بيعلى لعالي.
14. `IF probability == "medium" AND oldpeak == "severe" THEN High`
    - *EN*: Medium NN probability with severe Oldpeak escalates to High.
    - *AR*: لو احتمال المرض متوسط مع Oldpeak شديد، الخطر بيعلى لعالي.
15. `IF probability == "high" AND oldpeak == "normal" THEN High`
    - *EN*: High NN probability with normal Oldpeak remains High.
    - *AR*: لو احتمال المرض عالي والـ Oldpeak طبيعي، الخطر بيفضل عالي.
16. `IF probability == "high" AND oldpeak == "moderate" AND heart_rate == "normal" THEN High`
    - *EN*: High NN probability with moderate Oldpeak and normal HR remains High.
    - *AR*: لو احتمال المرض عالي مع Oldpeak متوسط وضربات قلب طبيعية، الخطر بيفضل عالي.
17. `IF probability == "high" AND oldpeak == "moderate" AND heart_rate == "low" THEN Very High`
    - *EN*: High NN probability with moderate Oldpeak and low HR escalates to Very High.
    - *AR*: لو احتمال المرض عالي مع Oldpeak متوسط وضربات قلب قليلة، الخطر بيعلى لعالي جداً.
18. `IF probability == "high" AND oldpeak == "severe" THEN Very High`
    - *EN*: High NN probability with severe Oldpeak escalates to Very High.
    - *AR*: لو احتمال المرض عالي مع Oldpeak شديد، الخطر بيعلى لعالي جداً.
19. `IF probability == "very_high" THEN Very High`
    - *EN*: Very high NN probability always maps to Very High risk.
    - *AR*: لو احتمال المرض عالي جداً، الخطر دايماً بيبقى عالي جداً.

---

## 4. Threshold Optimization Report (Train 5-Fold CV & Validation Only)

| System / Objective | Threshold | CV F1 | CV AUC | Val Acc | Val Prec | Val Rec | Val F1 | Val AUC | Val FP / FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| NN Only (`fixed_0.5`) | `0.5000` | `0.8766` | `0.9199` | `0.8406` | `0.8649` | `0.8421` | `0.8533` | `0.9238` | `10 / 12` |
| NN Only (`max_f1`) | `0.3102` | `0.8751` | `0.9190` | `0.8551` | `0.8333` | `0.9211` | `0.8750` | `0.9238` | `14 / 6` |
| NN Only (`max_balanced_acc` / `youden_j`) | `0.7012` | `0.8704` | `0.9190` | `0.8478` | `0.9231` | `0.7895` | `0.8511` | `0.9238` | `5 / 16` |
| Original Hybrid (`HYB_05`, `max_f1`) | `50.0000` | `0.8726` | `0.9084` | `0.8406` | `0.8214` | `0.9079` | `0.8625` | `0.8964` | `15 / 7` |
| **Optimized Hybrid (`HYB_20`, `max_f1`)** | **`31.0231`** | `0.8742` | **`0.9204`** | **`0.8623`** | `0.8353` | **`0.9342`** | **`0.8820`** | **`0.9315`** | `14 / 5` |
| Optimized Hybrid (`HYB_42`, `max_balanced_acc`) | `40.1741` | `0.8756` | `0.9188` | `0.8551` | `0.8500` | `0.8947` | `0.8718` | `0.9251` | `12 / 8` |
