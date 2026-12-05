"""
inference.py - load the final model and explain one record. Used by the dashboard (app.py) and by the tests.
"""
import json

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from .config import CODED_LABELS, FEATURE_COLUMNS, MODELS_DIR, YESNO, FEATURES
from .explain import base_value, contribution_table, make_explainer, shap_matrix

MODEL_FILE = MODELS_DIR / "final_xgb_model.json"
INFO_FILE = MODELS_DIR / "final_model_info.json"


def models_exist() -> bool:
    return MODEL_FILE.exists() and INFO_FILE.exists()


def load_final(train_if_missing: bool = True):
    """Return (classifier, info). If the saved files are missing, run the threshold/final-model training once."""
    if not models_exist():
        if not train_if_missing:
            raise FileNotFoundError("models/ is empty - run  python 03_threshold_and_final_model.py  first")
        from .final_model import save_final, train_final
        save_final(train_final(verbose=False), MODELS_DIR)
    info = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    clf = XGBClassifier()
    clf.load_model(str(MODEL_FILE))
    return clf, info


def readable_value(feature: str, value) -> str:
    """'Fair' for GenHlth = 4, 'Yes' for HighBP = 1, '27.5' for BMI = 27.5."""
    if feature in CODED_LABELS:
        return CODED_LABELS[feature].get(int(value), str(value))
    if FEATURES[feature][0] == "binary":
        return YESNO.get(int(value), str(value))
    return f"{float(value):g}"


def validate_record(record: dict) -> dict:
    """All 21 features present and inside their valid range; returns the record in model feature order."""
    missing = [c for c in FEATURE_COLUMNS if c not in record]
    if missing:
        raise ValueError(f"missing features: {missing}")
    for c in FEATURE_COLUMNS:
        _, lo, hi, _ = FEATURES[c]
        if not lo <= float(record[c]) <= hi:
            raise ValueError(f"{c} = {record[c]} is outside the valid range {lo}-{hi}")
    return {c: float(record[c]) for c in FEATURE_COLUMNS}


def predict_record(clf, explainer, info: dict, record: dict) -> dict:
    """Probability, class at the saved threshold, and the SHAP explanation of one record."""
    rec = validate_record(record)
    row = pd.DataFrame([rec])[info["feature_order"]]        # model expects exactly this column order
    proba = float(clf.predict_proba(row)[0, 1])
    values = shap_matrix(explainer, row)[0]
    return {"probability": proba, "threshold": info["threshold"], "predicted_class": int(proba >= info["threshold"]),
            "row": row.iloc[0], "shap_values": values, "base_value": base_value(explainer),
            "raw_output": float(clf.predict(row, output_margin=True)[0]),
            "contributions": contribution_table(values, row.iloc[0])}


def make_explainer_for(clf):
    return make_explainer(clf)
