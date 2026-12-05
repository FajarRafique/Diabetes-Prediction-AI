"""
modeling.py - the three algorithms, Random Over-Sampling, and the evaluation metrics.

Settings are the ones written in the report (section 3.3 and 3.4):
  * Logistic Regression: StandardScaler -> LogisticRegression(max_iter=1000)
  * Random Forest:       RandomForestClassifier(random_state=42, n_jobs=-1)
  * XGBoost:             100 trees, learning rate 0.1, max depth 6, random_state 42, logloss
  * Random Over-Sampling: sampling_strategy=0.5, applied ONLY to the training data inside a
    pipeline (imbalanced-learn), never to validation or test data.
"""
import numpy as np
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import ROS_STRATEGY, SEED, XGB_PARAMS

ALGORITHMS = ["Logistic Regression", "Random Forest", "XGBoost"]


def experiment_names():
    """The six experiments of the report, in the order of Table 2."""
    names = []
    for algo in ALGORITHMS:
        names += [algo, f"{algo} + ROS"]
    return names


def make_classifier(algo: str):
    if algo == "Logistic Regression":
        return LogisticRegression(max_iter=1000)
    if algo == "Random Forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1)
    if algo == "XGBoost":
        return XGBClassifier(**XGB_PARAMS)
    raise ValueError(algo)


def build_model(name: str):
    """
    Build one of the six experiments from its name, e.g. "XGBoost" or "XGBoost + ROS".
    With ROS the over-sampler is the first pipeline step, so it only ever sees the training rows
    that are passed to .fit().
    """
    ros = name.endswith(" + ROS")
    algo = name.replace(" + ROS", "")
    steps = []
    if ros:
        steps.append(("ros", RandomOverSampler(sampling_strategy=ROS_STRATEGY, random_state=SEED)))
    if algo == "Logistic Regression":
        steps.append(("scaler", StandardScaler()))        # only the linear model needs scaling
    steps.append(("clf", make_classifier(algo)))
    return ImbPipeline(steps)


def display_name(name: str) -> str:
    """Name used in charts: '... (Random Oversampling 0.5)' for the ROS experiments."""
    return name.replace(" + ROS", f" (Random Oversampling {ROS_STRATEGY})")


def ros_counts(y_train) -> dict:
    """Training class counts before / after Random Over-Sampling (report table in 3.4)."""
    y = np.asarray(y_train)
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    n1_after = int(n0 * ROS_STRATEGY) if n1 < n0 * ROS_STRATEGY else n1
    return {"before": {"no_diabetes": n0, "diabetes": n1, "total": n0 + n1},
            "after": {"no_diabetes": n0, "diabetes": n1_after, "total": n0 + n1_after}}


def evaluate(y_true, proba, threshold=0.5) -> dict:
    """Accuracy, precision, recall, F1, ROC-AUC and the confusion counts at a decision threshold."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"threshold": threshold,
            "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, proba),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
