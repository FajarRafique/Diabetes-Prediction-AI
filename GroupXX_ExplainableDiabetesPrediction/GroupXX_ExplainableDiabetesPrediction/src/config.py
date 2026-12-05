"""
config.py - paths, constants and feature descriptions shared by every script.

Everything the other files must agree on (file locations, random seed, column names, the
settings written in the report) lives here, so there is one source of truth.
"""
from pathlib import Path

# ------------------------------------------------------------------ paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "diabetes_012_health_indicators_BRFSS2015.csv"
RESULTS = ROOT / "Results"
EDA_DIR = RESULTS / "EDA"
COMPARE_DIR = RESULTS / "Model_Comparison"
THRESHOLD_DIR = RESULTS / "Threshold_Selection"
SHAP_DIR = RESULTS / "SHAP"
MODELS_DIR = ROOT / "models"

# ------------------------------------------------------------------ settings from the report
SEED = 42                       # random_state everywhere
TARGET = "Diabetes_012"         # 0 = no diabetes, 1 = prediabetes, 2 = diabetes
TEST_SIZE = 0.30                # 70 / 30 train-test split (report, section 2.6)
VAL_SIZE = 0.20                 # validation part of the training set for threshold search (3.6)
ROS_STRATEGY = 0.5              # minority = 50% of majority after Random Over-Sampling (3.4)
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(17)]    # 0.10, 0.15, ... 0.90 (3.6)
DEFAULT_THRESHOLD = 0.50        # used for the six model experiments (3.6)

# How the TRAIN/TEST split treats identical feature patterns (same 21 answers):
#   "group"      - stratified AND group-aware: no feature pattern is in both train and test, and the
#                  class counts are exactly the ones in the report (67,546 test rows; 57,017 / 10,529).
#   "stratified" - ordinary stratified row split (639 feature patterns end up on both sides).
# The report says the later validation split (threshold search) is stratified but NOT group-aware.
# Change SPLIT_MODE here, or pass  --split stratified  to a script, to compare.
SPLIT_MODE = "group"
VAL_SPLIT_MODE = "stratified"

# XGBoost settings from the report (3.3.3)
XGB_PARAMS = dict(n_estimators=100, learning_rate=0.1, max_depth=6,
                  random_state=SEED, eval_metric="logloss")

# ------------------------------------------------------------------ features
# name -> (type, min, max, plain-language question)
FEATURES = {
    "HighBP":               ("binary", 0, 1, "Has a doctor told you that you have high blood pressure?"),
    "HighChol":             ("binary", 0, 1, "Has a doctor told you that you have high cholesterol?"),
    "CholCheck":            ("binary", 0, 1, "Have you had your cholesterol checked in the last 5 years?"),
    "BMI":                  ("numeric", 12, 98, "Body Mass Index (kg/m²)"),
    "Smoker":               ("binary", 0, 1, "Have you smoked at least 100 cigarettes in your life?"),
    "Stroke":               ("binary", 0, 1, "Have you ever had a stroke?"),
    "HeartDiseaseorAttack": ("binary", 0, 1, "Have you ever had coronary heart disease or a heart attack?"),
    "PhysActivity":         ("binary", 0, 1, "Any physical activity in the past 30 days (not counting your job)?"),
    "Fruits":               ("binary", 0, 1, "Do you eat fruit at least once a day?"),
    "Veggies":              ("binary", 0, 1, "Do you eat vegetables at least once a day?"),
    "HvyAlcoholConsump":    ("binary", 0, 1, "Heavy drinker? (men > 14 drinks/week, women > 7 drinks/week)"),
    "AnyHealthcare":        ("binary", 0, 1, "Do you have any kind of health-care coverage?"),
    "NoDocbcCost":          ("binary", 0, 1, "In the past year, did you skip seeing a doctor because of cost?"),
    "GenHlth":              ("ordinal", 1, 5, "How would you rate your general health?"),
    "MentHlth":             ("numeric", 0, 30, "Days of poor mental health in the past 30 days"),
    "PhysHlth":             ("numeric", 0, 30, "Days of poor physical health in the past 30 days"),
    "DiffWalk":             ("binary", 0, 1, "Serious difficulty walking or climbing stairs?"),
    "Sex":                  ("binary", 0, 1, "Sex (0 = female, 1 = male, as coded in the survey)"),
    "Age":                  ("ordinal", 1, 13, "Age group"),
    "Education":            ("ordinal", 1, 6, "Highest education level"),
    "Income":               ("ordinal", 1, 8, "Yearly household income"),
}
FEATURE_COLUMNS = list(FEATURES.keys())

# Human-readable labels for the coded survey answers (used by the dashboard and the plots)
GENHLTH_LABELS = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
AGE_LABELS = {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54",
              8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80 or older"}
EDUCATION_LABELS = {1: "Never attended school / kindergarten only", 2: "Grades 1-8",
                    3: "Grades 9-11 (some high school)", 4: "Grade 12 or GED (high-school graduate)",
                    5: "Some college / technical school", 6: "College graduate"}
INCOME_LABELS = {1: "Less than $10,000", 2: "$10,000 to < $15,000", 3: "$15,000 to < $20,000",
                 4: "$20,000 to < $25,000", 5: "$25,000 to < $35,000", 6: "$35,000 to < $50,000",
                 7: "$50,000 to < $75,000", 8: "$75,000 or more"}
SEX_LABELS = {0: "Female", 1: "Male"}
YESNO = {0: "No", 1: "Yes"}
CODED_LABELS = {"GenHlth": GENHLTH_LABELS, "Age": AGE_LABELS, "Education": EDUCATION_LABELS,
                "Income": INCOME_LABELS, "Sex": SEX_LABELS}

# The feature groups named in the report (2.2)
FEATURE_GROUPS = {
    "Health indicators": ["HighBP", "HighChol", "CholCheck", "BMI", "Stroke", "HeartDiseaseorAttack",
                          "GenHlth", "MentHlth", "PhysHlth", "DiffWalk"],
    "Lifestyle": ["Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"],
    "Access and background": ["AnyHealthcare", "NoDocbcCost", "Sex", "Age", "Education", "Income"],
}

BINARY_NAMES = ["No diabetes", "Diabetes"]
