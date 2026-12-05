"""
final_model.py - the threshold search and the final model (report 3.6 and 4.2).

    sub-train (80% of training) + validation (20%)   -> pick the threshold with the best validation F1
    final model = XGBoost + Random Over-Sampling, trained on the sub-train part only
    final model is scored ONCE on the untouched test set at that threshold.
"""
import json
import platform

import numpy as np
import pandas as pd
import sklearn
import xgboost

from .config import FEATURE_COLUMNS, FEATURES, MODELS_DIR, SPLIT_MODE, THRESHOLDS
from .data import prepare_binary, shared_patterns, train_test, train_validation
from .modeling import build_model, evaluate


def search_threshold(y_val, proba_val):
    """Metrics for every threshold in the grid; best = highest F1 (the first one if tied)."""
    rows = [evaluate(y_val, proba_val, t) for t in THRESHOLDS]
    table = pd.DataFrame(rows)[["threshold", "accuracy", "precision", "recall", "f1"]]
    best = float(table.loc[table["f1"].idxmax(), "threshold"])
    return table, best


def train_final(split_mode: str = SPLIT_MODE, verbose: bool = True):
    """Run the whole threshold + final-model procedure. Returns a dict with everything the scripts and the app need."""
    df = prepare_binary()
    X_train, X_test, y_train, y_test = train_test(df, split_mode)
    X_sub, X_val, y_sub, y_val = train_validation(X_train, y_train)
    if verbose:
        print(f"training {len(X_train):,} -> sub-train {len(X_sub):,} + validation {len(X_val):,};  test {len(X_test):,}")

    model = build_model("XGBoost + ROS").fit(X_sub, y_sub)
    table, best = search_threshold(y_val, model.predict_proba(X_val)[:, 1])
    proba_test = model.predict_proba(X_test)[:, 1]
    final = evaluate(y_test, proba_test, best)
    if verbose:
        print(f"best validation threshold {best:.2f} (validation F1 {100 * table['f1'].max():.2f}%)")
        print(f"test set at {best:.2f}: acc {100*final['accuracy']:.2f}  prec {100*final['precision']:.2f}  "
              f"rec {100*final['recall']:.2f}  F1 {100*final['f1']:.2f}  AUC {100*final['roc_auc']:.2f}")
    return {"model": model, "threshold_table": table, "threshold": best, "final": final, "proba_test": proba_test,
            "X_train": X_train, "X_sub": X_sub, "X_val": X_val, "X_test": X_test, "y_test": y_test,
            "split_mode": split_mode, "shared_train_val": shared_patterns(X_sub, X_val),
            "shared_train_test": shared_patterns(X_train, X_test)}


def model_info(result: dict) -> dict:
    """Everything the dashboard needs besides the model file."""
    f, X = result["final"], result["X_train"]
    return {
        "threshold": result["threshold"],
        "validation_f1": float(result["threshold_table"]["f1"].max()),
        "split_mode": result["split_mode"],
        "feature_order": FEATURE_COLUMNS,
        "feature_defaults": {c: float(X[c].median()) for c in FEATURE_COLUMNS},          # training medians
        "feature_ranges": {c: [FEATURES[c][1], FEATURES[c][2]] for c in FEATURE_COLUMNS},
        "test_metrics": {k: float(f[k]) for k in ("accuracy", "precision", "recall", "f1", "roc_auc")},
        "test_confusion": {k: int(f[k]) for k in ("tn", "fp", "fn", "tp")},
        "versions": {"python": platform.python_version(), "xgboost": xgboost.__version__, "scikit-learn": sklearn.__version__},
    }


def save_final(result: dict, directory=MODELS_DIR):
    """Save the classifier as xgboost JSON (version-stable) plus a small JSON with threshold, order and defaults."""
    directory.mkdir(parents=True, exist_ok=True)
    result["model"].named_steps["clf"].save_model(str(directory / "final_xgb_model.json"))
    (directory / "final_model_info.json").write_text(json.dumps(model_info(result), indent=2), encoding="utf-8")
    return directory
