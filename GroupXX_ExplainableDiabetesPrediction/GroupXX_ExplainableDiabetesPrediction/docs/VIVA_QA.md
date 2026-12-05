# Viva questions and short answers (numbers are from this code's `Results/`)

1. **What problem do you solve?** Predict from 21 survey answers whether a respondent reported diabetes (binary), and explain each prediction.
2. **Why drop prediabetes?** The project is defined as two-class; it means the model cannot say anything about prediabetes. 4,631 rows were removed.
3. **Why remove duplicates, and why keep conflicting labels?** 23,897 exact duplicates (same answers and same label) add no information. 1,536 answer patterns have both labels; there is no evidence which label is right, so they are kept and listed as a limitation.
4. **Why is accuracy misleading here?** 84.41 % of the 225,152 rows are "no diabetes", so predicting "no diabetes" for everyone already gives about 84 % accuracy. Baseline recall is only 17-20 %.
5. **What is group-aware splitting?** Records with identical answers are never split between train and test, so the model cannot be scored on rows it has effectively seen. Check: `shared_patterns(train, test) == 0`. A plain stratified split with the same counts shares 639 patterns.
6. **What does Random Over-Sampling do and where is it applied?** It repeats minority rows (diabetes 24,568 -> 66,519, `sampling_strategy=0.5`) in the training data only, as the first step of the pipeline. Test data is untouched.
7. **What changed with ROS?** Recall rose for all three algorithms (for example XGBoost 18.6 % -> 57.3 %), while precision and accuracy fell (precision 58.2 % -> 41.7 %). F1 is highest for XGBoost + ROS (48.24 %).
8. **Which model had the best accuracy / AUC / F1?** Baseline XGBoost: accuracy 85.23 %, AUC 82.28 %. XGBoost + ROS: F1 48.24 %, recall 57.25 %.
9. **How was 0.45 chosen?** Training set split 80/20 (126,084 / 31,522); thresholds 0.10-0.90 step 0.05; the highest validation F1 (48.29 %) is at 0.45. The test set was not used for this.
10. **Why do the final model and the "XGBoost + ROS" row differ?** The final model is trained on 80 % of the training set (the rest is validation) and uses threshold 0.45 instead of 0.50: accuracy 78.72 %, precision 38.90 %, recall 63.96 %, F1 48.38 %, AUC 82.15 %.
11. **What does 38.90 % precision mean?** About six of ten positive predictions are false alarms (FP 10,576 vs TP 6,734). Recall is higher (63.96 %): 6,734 of 10,529 diabetes cases are found.
12. **What is SHAP, and what are the values?** A way to split one prediction into feature contributions. Here they are in log-odds (raw model output), not percentage points. Base value + contributions = raw output; sigmoid of that is the probability.
13. **Which features matter most?** GenHlth (0.57 mean |SHAP|), HighBP (0.51), BMI (0.38), Age (0.38), HighChol (0.29). Association, not cause: for example CholCheck = 0 and heavy drinking push the output down, a survey artefact.
14. **Is the probability a real risk?** No. Oversampling inflates probabilities and no calibration was done; it is a model score.
15. **Limitations?** 2015 self-reported survey data; no prediabetes; conflicting labels; low precision; validation split not group-aware (333 shared patterns with the sub-train); no subgroup fairness analysis; no external validation; not for clinical use.
16. **What would you do next?** Group-aware validation, probability calibration, subgroup fairness analysis, an independent newer dataset.
17. **Which part was written with AI help?** The code (disclosed in the README). Be ready to open any file and explain it.
18. **Show a live change.** See the table in `docs/CODE_WALKTHROUGH.md` (ROS strategy, tree depth, threshold grid, split mode, dashboard answers).
