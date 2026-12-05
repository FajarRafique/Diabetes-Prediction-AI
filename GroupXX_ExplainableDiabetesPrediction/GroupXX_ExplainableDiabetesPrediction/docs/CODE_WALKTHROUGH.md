# Code walkthrough (read this before the viva)

## Which file does what, and which report section it supports

| File | What it does | Report section |
|---|---|---|
| `src/config.py` | every setting in one place: seed 42, 70/30 split, ROS 0.5, thresholds 0.10-0.90, XGBoost parameters, feature names/ranges, labels for the dashboard | 3.3-3.6 |
| `src/data.py` | load CSV and validate it; drop prediabetes; target 2 -> 1; drop exact duplicates; find feature patterns; **group-aware stratified split**; validation split; shared-pattern check | 2.1-2.6 |
| `src/modeling.py` | the six experiments as imbalanced-learn pipelines (`RandomOverSampler` is the first step, so it only sees training rows); `evaluate()` = accuracy, precision, recall, F1, ROC-AUC, confusion counts | 3.3-3.5 |
| `src/final_model.py` | 80/20 split of the training set, threshold search, final XGBoost + ROS model, saving to `models/` | 3.6, 4.2 |
| `src/explain.py` | SHAP TreeExplainer, waterfall plot, importance table (raw log-odds) | 3.7, 4.3 |
| `src/inference.py` | loads the saved model, validates a record, predicts and explains it (used by the dashboard and tests) | 3.8 |
| `01_eda.py` | dimensions, dtypes, statistics, target and feature distributions, correlation heatmap, duplicates, missing values, valid ranges, IQR outliers, conflicting labels | 3.2, 2.3-2.5 |
| `02_compare_models.py` | trains and scores the six experiments, comparison chart (sorted by F1), confusion matrices, report-vs-code table | 3.5, 4.1 |
| `03_threshold_and_final_model.py` | threshold curve, final metrics, final confusion matrix, saves the model | 3.6, 4.2 |
| `04_shap_explanations.py` | summary plot, importance bar, waterfall of one test record (2,000 explained test rows) | 3.7, 4.3 |
| `app.py` | Streamlit form with the 21 features in the report's three groups, probability, class at 0.45, waterfall, contribution table | 3.8, 4.4 |
| `tests/` | 16 automatic checks (counts equal the report, pipeline settings, SHAP additivity, dashboard runs) | - |

## Data flow in four lines

1. `prepare_binary()` -> 225,152 rows, 21 features + `y`.
2. `train_test()` -> 157,606 train / 67,546 test, no shared feature pattern.
3. Six pipelines fit on train, scored on test at 0.50 -> `Results/Model_Comparison/`.
4. XGBoost + ROS fit on 80 % of train, best validation F1 gives 0.45, scored once on test -> `models/`, dashboard, SHAP.

## Live parameter changes (the viva asks for them)

The first five rows were measured on XGBoost + ROS (group-aware split, seed 42); the others are expected directions - run them once before the viva.

| Change in `src/config.py` | Re-run | What you should see |
|---|---|---|
| `ROS_STRATEGY = 1.0` (fully balanced) | `02_compare_models.py` | XGBoost + ROS: recall 57.3 % -> 78.3 %, precision 41.7 % -> 32.9 %, accuracy 80.9 % -> 71.7 %, AUC unchanged (82.2 %) |
| `ROS_STRATEGY = 0.25` | same | recall 29.8 %, precision 53.2 %, accuracy 85.0 % - closer to the baseline |
| `XGB_PARAMS["max_depth"] = 3` | `02_` then `03_` | test AUC about the same (82.19 %): a simpler tree is enough |
| `XGB_PARAMS["max_depth"] = 10` | same | overfitting: train AUC 89.5 % but test AUC falls to 81.3 %, F1 46.5 % |
| `XGB_PARAMS["n_estimators"] = 300` | same | test AUC drops a little (81.9 %), F1 47.7 %, slower: more trees at depth 6 start to overfit |
| `THRESHOLDS = [0.3, 0.4, 0.5]` | `03_threshold_and_final_model.py` | best threshold changes to the best of the new grid |
| `TEST_SIZE = 0.2` | `run_all.py` | counts in `train_test_split.csv` change, metrics move by about +-1 point |
| `SPLIT_MODE = "stratified"` | `run_all.py` | same counts, 639 shared patterns, slightly different numbers |
| `SEED = 7` | `run_all.py` | different rows in train/test, metrics move by a few tenths of a point |

Dashboard: pick "Example: higher-risk profile" in the sidebar, press **Predict**, then change one answer (for example
General health from Fair to Excellent, or BMI from 34 to 24) and predict again - the probability and the waterfall change.

## Things the code deliberately does

* Over-sampling happens **inside** the pipeline, so the test set (and the validation set) always keep the real class mix.
* The threshold is chosen on **validation** data, never on the test set; the test set is used once for the final scores.
* The final model is trained on 80 % of the training set (126,084 rows) because the other 20 % was used to pick the threshold.
  That is why its numbers differ from the "XGBoost + ROS" row of the six-model table.
* SHAP values are raw log-odds: `base value + sum of contributions = raw output`; probability = sigmoid(raw output).
* Conflicting-label patterns (same 21 answers, different labels) are kept, not relabelled.
