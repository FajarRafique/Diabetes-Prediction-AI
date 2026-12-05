# Report vs code - what matches, what differs

The written report (`Diabetes_Prediction_AI_Report_Clickable_References_FINAL_v2.docx`) describes the pipeline this code
implements. This file compares the report's numbers with what `python run_all.py` prints (split mode `group`, seed 42).
It does **not** rewrite the report - the report text must stay yours (course Section 6). Use this table to correct the report in
your own words, or to decide what to change in the code.

## 1. Exact matches (nothing to do)

| Item | Report | Code |
|---|---|---|
| Original rows / columns | 253,680 / 22 | 253,680 / 22 |
| After removing prediabetes | 249,049 | 249,049 |
| Exact duplicates removed | 23,897 | 23,897 |
| Clean rows (no diabetes / diabetes) | 225,152 (190,055 / 35,097) | 225,152 (190,055 / 35,097) |
| Conflicting-label feature groups | 1,536 | 1,536 |
| Train / test rows | 157,606 / 67,546 | 157,606 / 67,546 |
| Train classes (0 / 1), test classes (0 / 1) | 133,038 / 24,568, 57,017 / 10,529 | same |
| Shared feature patterns train vs test | 0 | 0 |
| After Random Over-Sampling | diabetes 66,519, total 199,557 | same |
| Sub-train / validation rows | 126,084 / 31,522 | same |
| Chosen threshold | 0.45 | 0.45 |
| IQR outliers found in | BMI, MentHlth, PhysHlth | BMI (2.43 %), MentHlth (15.65 %), PhysHlth (14.82 %) |
| Top SHAP features | GenHlth, HighBP, BMI, Age, HighChol (then Sex, Income) | GenHlth, HighBP, BMI, Age, HighChol (then Income, Sex) |
| Best accuracy / best AUC | baseline XGBoost | baseline XGBoost |
| Best F1 and best recall | XGBoost + ROS | XGBoost + ROS |
| ROS raises recall for all three algorithms | yes | yes |

## 2. Numbers that differ (report -> code), in percent

Table 2, six experiments at threshold 0.50:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 84.91 -> 85.00 | 55.08 -> 56.15 | 17.42 -> 17.17 | 26.47 -> 26.30 | 80.89 -> 81.35 |
| Logistic Regression + ROS | 80.69 -> 80.87 | 40.82 -> 41.29 | 53.11 -> 53.87 | 46.16 -> 46.75 | 80.93 -> 81.39 |
| Random Forest | 84.75 -> 84.79 | 52.96 -> 53.19 | 19.09 -> 20.28 | 28.06 -> 29.36 | 79.11 -> 79.61 |
| Random Forest + ROS | 83.72 -> 83.78 | 46.51 -> 46.92 | 29.39 -> 30.80 | 36.01 -> 37.19 | 79.05 -> 79.52 |
| XGBoost | 85.25 -> 85.23 | 58.24 -> 58.23 | 19.10 -> 18.62 | 28.77 -> 28.21 | 81.84 -> 82.28 |
| XGBoost + ROS | 80.71 -> 80.85 | 41.34 -> 41.68 | 56.60 -> 57.25 | 47.78 -> 48.24 | 81.80 -> 82.19 |

Largest difference 1.41 points, mean 0.49 points. Every conclusion in the report's Results and Discussion still holds.

Threshold experiment and final model (XGBoost + ROS trained on the 80 % sub-train part):

| Item | Report | Code |
|---|---|---|
| Best validation F1 at 0.45 | 48.39 | 48.29 |
| Test accuracy / precision / recall / F1 / AUC | 78.50 / 38.50 / 63.52 / 47.94 / 81.75 | 78.72 / 38.90 / 63.96 / 48.38 / 82.15 |
| Confusion matrix TN / FP / FN / TP | 46,333 / 10,684 / 3,841 / 6,688 | 46,441 / 10,576 / 3,795 / 6,734 |

**Why the differences exist.** The class counts of the report's split are exactly reproducible, but *which* feature patterns land in
train or test depends on the exact grouping algorithm and seed that the original author used; that code is not part of this
project. Any group-aware split with the same counts gives slightly different rows. Nothing was tuned to chase the report's numbers.

**What to do.** The examiner can run your code, so the report's tables, figures (comparison chart, confusion matrix, SHAP plots)
and the dashboard screenshots must come from the code you submit. Re-run `python run_all.py`, copy the numbers from `Results/`
into the report, and re-take the figures from `Results/`.

## 3. The split claim in the report (section 2.6 and Limitations)

* The report says the split is *group-aware* with *no shared feature groups*, and that the later validation split is
  stratified but **not** group-aware.
* A plain stratified row split (`train_test_split(..., stratify=y, random_state=42)`) gives **exactly the same counts**
  (157,606 / 67,546, 133,038 / 24,568, 57,017 / 10,529) but puts **639 feature patterns on both sides**. So the counts alone do not
  prove the split was group-aware.
* This code implements a real group-aware split (`src/data.py`, `_group_aware_split`): whole feature patterns go to one side,
  and the class counts are then matched to the same numbers. `tests/test_data.py` checks both facts (counts equal the report, 0
  shared patterns; plain stratified shares > 0).
* Possible explanation (not verified): if "feature group" was checked together with the label, exact duplicates were already
  removed, so that check would report 0 shared groups even for a plain stratified split. Check how your own check was written
  before repeating the claim in the viva.
* Validation split (threshold search): stratified, not group-aware, as the report says (228-333 patterns are shared between
  sub-train and validation). That limitation is real and is already listed in the report.
* `python run_all.py --split stratified` shows the plain-split numbers (Results/alt_split_stratified/); they are further from the
  report (largest difference 4.67 points, Random Forest precision) than the group-aware ones.

## 4. Things in the report that look wrong or inconsistent (for you to fix in your own words)

1. **Section 4.1, last paragraph:** the Logistic Regression sentence says "... with ROS" twice. The 17.42 % / 26.47 % values
   are for the baseline model, the 53.11 % / 46.16 % values for the ROS model.
2. **Section 4.2 (text after the metrics table) and Section 6.2:** "The accuracy was 38.50 %" / "accuracy at the chosen cut-off is
   38.50 %". 38.50 % is the **precision**; the accuracy is 78.50 % (the report also says this in the next sentence).
3. **Section 3.5:** the precision definition ("... positive in the test group that are also positive in the validation group") is
   not the usual one. Precision = true positives / all records the model predicted as positive.
4. **Section 6.2:** "the validation train split was group-stratified" contradicts Section 3.6 ("stratified but not group-aware").
5. **Conclusion:** "Two baseline models (Logistic Regression, Random Forest, and XGBoost) ..." - it is three algorithms, each in two
   setups (baseline and ROS).
6. **Section 4.4, last sentence:** "... and is not the same as the accuracy or the performance at the selected threshold." looks
   like a leftover fragment.
7. **Section 4.2 after Table 3:** "6688 diabetes cases were correctly *ranked*" - the confusion matrix counts predicted classes, not
   rankings ("correctly identified" would be accurate).
8. **Formatting:** the sentence "An imbalanced-learn pipeline was used for oversampling only on the training data ..." in 3.4 and the
   confusion-matrix paragraph in 4.2 are formatted as headings; figure numbers jump from Figure 6 to Figure 9.
9. **SHAP text (4.3):** correct to say values are raw log-odds. Add that the beeswarm shows `CholCheck = 0` and heavy drinking
   pushing the output *down* - a survey artefact, which is exactly why the report says "association, not cause".

## 5. Before you submit

- [ ] Report numbers and figures regenerated from `Results/` of the final code.
- [ ] Section 2.6 wording matches what you can show (`shared_patterns(train, test) == 0` in the code).
- [ ] Items in section 4 corrected, in your own words.
- [ ] Everyone in the group has committed to the GitHub repo and can explain `docs/CODE_WALKTHROUGH.md`.
