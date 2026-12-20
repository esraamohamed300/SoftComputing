# Original 22 Fuzzy Rules (`part2/neuro_fuzzy.py` — Configuration B)

All 22 rules below are extracted verbatim from `RULES_B` in `part2/neuro_fuzzy.py`:
- **AND operator**: `min(...)` across all conditions in a rule's `IF` clause.
- **OR (aggregation) operator**: `max(...)` across rules sharing the same `THEN` consequent.
- **Rule weights**: Unweighted (`1.0` for all 22 rules).
- **Defuzzification**: Weighted average over `PEAKS = {"Very Low": 0, "Low": 25, "Medium": 50, "High": 75, "Very High": 100}`.

---

### Rule 1
- **Rule Number**: 1
- **Exact IF Conditions**: `probability == "very_low" AND oldpeak == "normal" AND heart_rate == "normal"`
- **Exact THEN Consequent**: `Very Low`
- **Operators / Weight**: `AND = min`, `OR = max` (aggregation), Weight = `1.0`
- **English Explanation**: If the NN predicts very low disease probability, ST depression (Oldpeak) is normal, and achieved heart rate percentage is normal, then risk is Very Low.
- **Egyptian Arabic Explanation**: لو الشبكة العصبية بتتوقع إن احتمال المرض قليل جداً، والـ Oldpeak طبيعي، ونسبة ضربات القلب طبيعية، يبقى مستوى الخطر قليل جداً.
- **Contribution to Risk Assessment**: Establishes the lowest baseline risk when all three indicators agree the patient is healthy.

### Rule 2
- **Rule Number**: 2
- **Exact IF Conditions**: `probability == "very_low" AND oldpeak == "normal" AND heart_rate == "low"`
- **Exact THEN Consequent**: `Low`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts very low probability and Oldpeak is normal, but heart rate percentage is low, risk is raised one level to Low.
- **Egyptian Arabic Explanation**: لو احتمال المرض قليل جداً والـ Oldpeak طبيعي، بس نسبة ضربات القلب قليلة، الخطر بيزيد درجة واحدة ويبقى قليل.
- **Contribution to Risk Assessment**: Flags mild chronotropic incompetence (low peak heart rate) as a slight caution even when NN probability is very low.

### Rule 3
- **Rule Number**: 3
- **Exact IF Conditions**: `probability == "very_low" AND oldpeak == "moderate" AND heart_rate == "normal"`
- **Exact THEN Consequent**: `Low`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts very low probability and heart rate is normal, but Oldpeak is moderate, risk is raised to Low.
- **Egyptian Arabic Explanation**: لو احتمال المرض قليل جداً وضربات القلب طبيعية، بس الـ Oldpeak متوسط، الخطر بيتصنف كقليل.
- **Contribution to Risk Assessment**: Accounts for moderate ST depression as a mild risk factor when NN probability is very low.

### Rule 4
- **Rule Number**: 4
- **Exact IF Conditions**: `probability == "very_low" AND oldpeak == "moderate" AND heart_rate == "low"`
- **Exact THEN Consequent**: `Medium`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts very low probability, but both Oldpeak is moderate and heart rate percentage is low, risk is escalated to Medium.
- **Egyptian Arabic Explanation**: لو احتمال المرض قليل جداً، بس في نفس الوقت الـ Oldpeak متوسط ونسبة ضربات القلب قليلة، الخطر بيعلى لمتوسط.
- **Contribution to Risk Assessment**: Captures the combined warning of two abnormal exercise-test measurements despite a low NN probability.

### Rule 5
- **Rule Number**: 5
- **Exact IF Conditions**: `probability == "very_low" AND oldpeak == "severe"`
- **Exact THEN Consequent**: `Medium`
- **Operators / Weight**: `AND = min` (single condition here), `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts very low probability but Oldpeak is severe, risk is escalated to Medium regardless of heart rate.
- **Egyptian Arabic Explanation**: لو احتمال المرض قليل جداً بس الـ Oldpeak شديد، الخطر بيبقى متوسط بغض النظر عن ضربات القلب.
- **Contribution to Risk Assessment**: Prevents severe ST depression from being dismissed as Very Low risk.

### Rule 6
- **Rule Number**: 6
- **Exact IF Conditions**: `probability == "low" AND oldpeak == "normal" AND heart_rate == "normal"`
- **Exact THEN Consequent**: `Low`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts low probability, Oldpeak is normal, and heart rate percentage is normal, risk remains Low.
- **Egyptian Arabic Explanation**: لو احتمال المرض قليل والـ Oldpeak طبيعي ونسبة ضربات القلب طبيعية، الخطر بيفضل قليل.
- **Contribution to Risk Assessment**: Preserves the NN's Low-risk assessment when exercise measurements are normal.

### Rule 7
- **Rule Number**: 7
- **Exact IF Conditions**: `probability == "low" AND oldpeak == "normal" AND heart_rate == "low"`
- **Exact THEN Consequent**: `Medium`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts low probability and Oldpeak is normal, but heart rate percentage is low, risk is raised to Medium.
- **Egyptian Arabic Explanation**: لو احتمال المرض قليل والـ Oldpeak طبيعي، بس نسبة ضربات القلب قليلة، الخطر بيعلى لمتوسط.
- **Contribution to Risk Assessment**: Escalates low-probability patients with reduced peak heart rate (a major source of false positives in the original Hybrid).

### Rule 8
- **Rule Number**: 8
- **Exact IF Conditions**: `probability == "low" AND oldpeak == "moderate" AND heart_rate == "normal"`
- **Exact THEN Consequent**: `Low`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts low probability, Oldpeak is moderate, and heart rate is normal, risk stays Low.
- **Egyptian Arabic Explanation**: لو احتمال المرض قليل والـ Oldpeak متوسط بس ضربات القلب طبيعية، الخطر بيفضل قليل.
- **Contribution to Risk Assessment**: Avoids over-escalating a low NN probability when heart rate response is normal and Oldpeak is only moderate.

### Rule 9
- **Rule Number**: 9
- **Exact IF Conditions**: `probability == "low" AND oldpeak == "moderate" AND heart_rate == "low"`
- **Exact THEN Consequent**: `Medium`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts low probability, Oldpeak is moderate, and heart rate is low, risk becomes Medium.
- **Egyptian Arabic Explanation**: لو احتمال المرض قليل والـ Oldpeak متوسط وضربات القلب قليلة، الخطر بيبقى متوسط.
- **Contribution to Risk Assessment**: Combines borderline ST depression and low heart rate to move a low-probability case into Medium risk.

### Rule 10
- **Rule Number**: 10
- **Exact IF Conditions**: `probability == "low" AND oldpeak == "severe" AND heart_rate == "normal"`
- **Exact THEN Consequent**: `Medium`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts low probability and heart rate is normal, but Oldpeak is severe, risk is raised to Medium.
- **Egyptian Arabic Explanation**: لو احتمال المرض قليل وضربات القلب طبيعية بس الـ Oldpeak شديد، الخطر بيعلى لمتوسط.
- **Contribution to Risk Assessment**: Flags severe ST depression for closer review even when NN probability is low.

### Rule 11
- **Rule Number**: 11
- **Exact IF Conditions**: `probability == "low" AND oldpeak == "severe" AND heart_rate == "low"`
- **Exact THEN Consequent**: `High`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts low probability, but Oldpeak is severe and heart rate is low, risk is escalated to High.
- **Egyptian Arabic Explanation**: لو احتمال المرض قليل بس الـ Oldpeak شديد وضربات القلب قليلة، الخطر بيعلى لعالي.
- **Contribution to Risk Assessment**: Overrides a low NN prediction when both exercise stress indicators are strongly abnormal.

### Rule 12
- **Rule Number**: 12
- **Exact IF Conditions**: `probability == "medium" AND oldpeak == "normal" AND heart_rate == "normal"`
- **Exact THEN Consequent**: `Medium`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts medium probability and both Oldpeak and heart rate are normal, risk stays Medium.
- **Egyptian Arabic Explanation**: لو احتمال المرض متوسط والـ Oldpeak وضربات القلب طبيعيين، الخطر بيفضل متوسط.
- **Contribution to Risk Assessment**: Maintains a neutral Medium risk for uncertain NN predictions with normal exercise metrics.

### Rule 13
- **Rule Number**: 13
- **Exact IF Conditions**: `probability == "medium" AND oldpeak == "normal" AND heart_rate == "low"`
- **Exact THEN Consequent**: `High`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts medium probability and Oldpeak is normal, but heart rate is low, risk is escalated to High.
- **Egyptian Arabic Explanation**: لو احتمال المرض متوسط والـ Oldpeak طبيعي بس ضربات القلب قليلة، الخطر بيعلى لعالي.
- **Contribution to Risk Assessment**: Treats low heart rate in borderline patients as High risk (a key contributor to extra false positives in the original Hybrid).

### Rule 14
- **Rule Number**: 14
- **Exact IF Conditions**: `probability == "medium" AND oldpeak == "moderate" AND heart_rate == "normal"`
- **Exact THEN Consequent**: `Medium`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts medium probability, Oldpeak is moderate, and heart rate is normal, risk remains Medium.
- **Egyptian Arabic Explanation**: لو احتمال المرض متوسط والـ Oldpeak متوسط وضربات القلب طبيعية، الخطر بيفضل متوسط.
- **Contribution to Risk Assessment**: Keeps borderline cases in Medium when heart rate response is adequate.

### Rule 15
- **Rule Number**: 15
- **Exact IF Conditions**: `probability == "medium" AND oldpeak == "moderate" AND heart_rate == "low"`
- **Exact THEN Consequent**: `High`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts medium probability, Oldpeak is moderate, and heart rate is low, risk is escalated to High.
- **Egyptian Arabic Explanation**: لو احتمال المرض متوسط والـ Oldpeak متوسط وضربات القلب قليلة، الخطر بيعلى لعالي.
- **Contribution to Risk Assessment**: Escalates borderline NN predictions when both Oldpeak and heart rate are unfavorable.

### Rule 16
- **Rule Number**: 16
- **Exact IF Conditions**: `probability == "medium" AND oldpeak == "severe"`
- **Exact THEN Consequent**: `High`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts medium probability and Oldpeak is severe, risk is escalated to High regardless of heart rate.
- **Egyptian Arabic Explanation**: لو احتمال المرض متوسط والـ Oldpeak شديد، الخطر بيعلى لعالي بغض النظر عن ضربات القلب.
- **Contribution to Risk Assessment**: Resolves NN uncertainty upward when severe ST depression is present.

### Rule 17
- **Rule Number**: 17
- **Exact IF Conditions**: `probability == "high" AND oldpeak == "normal" AND heart_rate == "normal"`
- **Exact THEN Consequent**: `High`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts high probability and both Oldpeak and heart rate are normal, risk remains High.
- **Egyptian Arabic Explanation**: لو احتمال المرض عالي والـ Oldpeak وضربات القلب طبيعيين، الخطر بيفضل عالي.
- **Contribution to Risk Assessment**: Preserves the NN's High-risk classification without lowering it.

### Rule 18
- **Rule Number**: 18
- **Exact IF Conditions**: `probability == "high" AND oldpeak == "normal" AND heart_rate == "low"`
- **Exact THEN Consequent**: `High`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts high probability, Oldpeak is normal, and heart rate is low, risk stays High.
- **Egyptian Arabic Explanation**: لو احتمال المرض عالي والـ Oldpeak طبيعي وضربات القلب قليلة، الخطر بيفضل عالي.
- **Contribution to Risk Assessment**: Confirms High risk when NN probability is high and heart rate is low.

### Rule 19
- **Rule Number**: 19
- **Exact IF Conditions**: `probability == "high" AND oldpeak == "moderate" AND heart_rate == "normal"`
- **Exact THEN Consequent**: `High`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts high probability, Oldpeak is moderate, and heart rate is normal, risk remains High.
- **Egyptian Arabic Explanation**: لو احتمال المرض عالي والـ Oldpeak متوسط وضربات القلب طبيعية، الخطر بيفضل عالي.
- **Contribution to Risk Assessment**: Maintains High risk for high-probability patients with moderate ST depression.

### Rule 20
- **Rule Number**: 20
- **Exact IF Conditions**: `probability == "high" AND oldpeak == "moderate" AND heart_rate == "low"`
- **Exact THEN Consequent**: `Very High`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts high probability, Oldpeak is moderate, and heart rate is low, risk is escalated to Very High.
- **Egyptian Arabic Explanation**: لو احتمال المرض عالي والـ Oldpeak متوسط وضربات القلب قليلة، الخطر بيعلى لعالي جداً.
- **Contribution to Risk Assessment**: Identifies compounding risk factors in already high-probability patients.

### Rule 21
- **Rule Number**: 21
- **Exact IF Conditions**: `probability == "high" AND oldpeak == "severe"`
- **Exact THEN Consequent**: `Very High`
- **Operators / Weight**: `AND = min`, `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts high probability and Oldpeak is severe, risk is escalated to Very High regardless of heart rate.
- **Egyptian Arabic Explanation**: لو احتمال المرض عالي والـ Oldpeak شديد، الخطر بيعلى لعالي جداً بغض النظر عن ضربات القلب.
- **Contribution to Risk Assessment**: Marks patients with both high NN probability and severe ST depression as top-priority Very High risk.

### Rule 22
- **Rule Number**: 22
- **Exact IF Conditions**: `probability == "very_high"`
- **Exact THEN Consequent**: `Very High`
- **Operators / Weight**: Single condition (no `AND`), `OR = max`, Weight = `1.0`
- **English Explanation**: If the NN predicts very high probability, risk is always Very High regardless of Oldpeak or heart rate.
- **Egyptian Arabic Explanation**: لو احتمال المرض عالي جداً، الخطر دايماً بيبقى عالي جداً بغض النظر عن الـ Oldpeak أو ضربات القلب.
- **Contribution to Risk Assessment**: Ensures the highest-confidence NN predictions always remain in the Very High risk category.
