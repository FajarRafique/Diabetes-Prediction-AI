# Explainable AI-Based Diabetes Prediction System

University of Lahore - AI semester project. **Group: Group<No>_ExplainableDiabetesPrediction** (replace `<No>` and list the members below).

Binary diabetes prediction (no diabetes vs diabetes) from the CDC BRFSS 2015 *Diabetes Health Indicators* survey data, with
Logistic Regression, Random Forest and XGBoost (baseline and with Random Over-Sampling), a validation-based decision threshold,
SHAP explanations and a Streamlit dashboard. This repository is the code that produces every table and figure of the written report.

> **Academic prototype only - not a medical diagnostic device.**

## Team

| Member | Roll no. | Main contribution |
|---|---|---|
| (name) | | |
| (name) | | |
| (name) | | |

## AI-assistance disclosure (Section 6 of the course guidelines)

The **code** in this repository was written with the help of an AI assistant (Claude, by Anthropic) and then reviewed, run and
tested by the group. The group members are expected to understand every file; `docs/CODE_WALKTHROUGH.md` and `docs/VIVA_QA.md`
explain what each part does. **The written report was written by the group members themselves**; no AI-written report text is
used. (If this statement is not true for your group, change it before submission - it must be accurate.)

## What is in the folder

```
app.py                           Streamlit dashboard (form -> probability, class, SHAP waterfall, table)
run_all.py                       runs steps 01-04 in order
01_eda.py                        exploratory data analysis            -> Results/EDA/
02_compare_models.py             six experiments (3 algorithms x baseline/ROS) -> Results/Model_Comparison/
03_threshold_and_final_model.py  threshold search + final model       -> Results/Threshold_Selection/, models/
04_shap_explanations.py          SHAP summary, importance, waterfall  -> Results/SHAP/
src/                             config.py (all settings) data.py modeling.py final_model.py explain.py inference.py plotting.py
tests/                           pytest checks (counts equal the report, model settings, SHAP additivity, dashboard runs)
data/                            diabetes_012_health_indicators_BRFSS2015.csv
docs/                            REPORT_VS_CODE_CHECK.md, CODE_WALKTHROUGH.md, VIVA_QA.md, TEAM_AND_COMMIT_PLAN.md, screenshots/
Results/                         every table and figure the scripts produce (re-created by run_all.py)
models/                          final XGBoost model (JSON) + threshold/feature info used by the dashboard
```

## Run it (Windows PowerShell, from inside this folder)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py                 # about 1-2 minutes: EDA, models, threshold, SHAP
.\.venv\Scripts\python.exe -m streamlit run app.py    # dashboard at http://localhost:8501
.\.venv\Scripts\python.exe -m pytest -q               # 16 tests
```

macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python run_all.py && streamlit run app.py`.

If `models/` is empty, the dashboard trains the final model once by itself (a few seconds).

## Method in one page (numbers from `Results/`, split mode `group`)

* **Data:** 253,680 rows -> drop prediabetes (4,631) -> binary target -> drop exact duplicates (23,897) = **225,152** rows
  (190,055 no diabetes / 35,097 diabetes). 1,536 feature patterns occur with both labels; they are kept and reported as a limitation.
* **Split (70/30):** group-aware and stratified - identical feature patterns never sit in both train and test.
  Train 157,606 (133,038 / 24,568), test 67,546 (57,017 / 10,529). Check: `shared_patterns(train, test) == 0`.
* **Six experiments** at threshold 0.50, same test set. Random Over-Sampling (`sampling_strategy=0.5`) is the first step of an
  imbalanced-learn pipeline, so it only touches the training rows (diabetes 24,568 -> 66,519).
* **Threshold:** training set split 80/20 (126,084 / 31,522, stratified); thresholds 0.10-0.90 in steps of 0.05; best validation F1 at
  **0.45**. The final XGBoost + ROS model is trained on the 80 % part and scored once on the test set at 0.45.
* **SHAP:** `TreeExplainer`, values in raw log-odds (not percentage points).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 85.00 | 56.15 | 17.17 | 26.30 | 81.35 |
| Logistic Regression + ROS | 80.87 | 41.29 | 53.87 | 46.75 | 81.39 |
| Random Forest | 84.79 | 53.19 | 20.28 | 29.36 | 79.61 |
| Random Forest + ROS | 83.78 | 46.92 | 30.80 | 37.19 | 79.52 |
| XGBoost | 85.23 | 58.23 | 18.62 | 28.21 | 82.28 |
| **XGBoost + ROS** | 80.85 | 41.68 | **57.25** | **48.24** | 82.19 |

Final model at threshold 0.45 on the test set: accuracy 78.72 %, precision 38.90 %, recall 63.96 %, F1 48.38 %, ROC-AUC 82.15 %
(TN 46,441, FP 10,576, FN 3,795, TP 6,734). Top SHAP features: GenHlth, HighBP, BMI, Age, HighChol.

Re-run any time: results are deterministic (`random_state=42`). If your report quotes different numbers, see
`docs/REPORT_VS_CODE_CHECK.md` - the report's tables must be the ones this code prints.

## Change a parameter live (viva)

All settings are in `src/config.py` (`SEED`, `TEST_SIZE`, `ROS_STRATEGY`, `THRESHOLDS`, `XGB_PARAMS`, `SPLIT_MODE`), then re-run
the script of the step you changed. `python run_all.py --split stratified` compares with a plain stratified split
(results go to `Results/alt_split_stratified/`).

## Limitations and Responsible AI (short)

2015 self-reported survey data; no prediabetes class; same-answer records with different labels; probabilities are not calibrated
(oversampling inflates them); precision at 0.45 is only ~39 %, so most positive predictions are false alarms; no subgroup
fairness analysis and no external validation; SHAP shows what the model uses, not what causes diabetes; the dashboard is not
for clinical use or for self-diagnosis. Details: report section 6.

## Dataset citation

Centers for Disease Control and Prevention. *Behavioral Risk Factor Surveillance System (BRFSS) 2015.* Cleaned/binned version:
Teboul, A. *Diabetes Health Indicators Dataset* (Kaggle), https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
