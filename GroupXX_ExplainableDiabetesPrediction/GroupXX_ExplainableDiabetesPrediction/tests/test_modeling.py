"""Model construction: oversampling only inside the pipeline, settings from the report."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import FEATURE_COLUMNS
from src.modeling import build_model, evaluate, experiment_names


def test_six_experiments_in_report_order():
    assert experiment_names() == ["Logistic Regression", "Logistic Regression + ROS", "Random Forest",
                                  "Random Forest + ROS", "XGBoost", "XGBoost + ROS"]


def test_pipeline_settings():
    lr = build_model("Logistic Regression + ROS")
    assert [n for n, _ in lr.steps] == ["ros", "scaler", "clf"]
    assert isinstance(lr.named_steps["ros"], RandomOverSampler) and lr.named_steps["ros"].sampling_strategy == 0.5
    assert isinstance(lr.named_steps["scaler"], StandardScaler)
    assert isinstance(lr.named_steps["clf"], LogisticRegression) and lr.named_steps["clf"].max_iter == 1000
    xgb = build_model("XGBoost").named_steps["clf"]
    assert isinstance(xgb, XGBClassifier)
    assert (xgb.n_estimators, xgb.learning_rate, xgb.max_depth, xgb.random_state) == (100, 0.1, 6, 42)
    assert [n for n, _ in build_model("Random Forest").steps] == ["clf"]


def test_oversampling_never_touches_prediction_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.integers(0, 2, size=(400, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    y = np.r_[np.zeros(340, int), np.ones(60, int)]
    model = build_model("XGBoost + ROS").fit(X, y)
    assert model.predict_proba(X.iloc[:25]).shape == (25, 2)        # same number of rows out as in


def test_evaluate_matches_hand_calculation():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.4, 0.9, 0.8, 0.3, 0.5])
    r = evaluate(y, p, 0.5)
    assert (r["tn"], r["fp"], r["fn"], r["tp"]) == (3, 1, 1, 3)
    assert r["accuracy"] == 0.75 and r["precision"] == 0.75 and r["recall"] == 0.75 and r["f1"] == 0.75
