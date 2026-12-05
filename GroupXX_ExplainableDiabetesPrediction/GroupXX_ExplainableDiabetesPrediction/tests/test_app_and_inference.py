"""The saved model, the explanation and the Streamlit dashboard (needs models/ from 03_threshold_and_final_model.py)."""
from pathlib import Path

import pytest

from src.config import FEATURE_COLUMNS, FEATURES
from src.inference import load_final, make_explainer_for, models_exist, predict_record, validate_record

APP = Path(__file__).resolve().parent.parent / "app.py"
pytestmark = pytest.mark.skipif(not models_exist(), reason="run python 03_threshold_and_final_model.py first")

LOW = dict(HighBP=0, HighChol=0, CholCheck=1, BMI=23, Stroke=0, HeartDiseaseorAttack=0, GenHlth=2, MentHlth=0, PhysHlth=0,
           DiffWalk=0, Smoker=0, PhysActivity=1, Fruits=1, Veggies=1, HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=0,
           Sex=0, Age=4, Education=6, Income=8)
HIGH = dict(HighBP=1, HighChol=1, CholCheck=1, BMI=34, Stroke=0, HeartDiseaseorAttack=1, GenHlth=4, MentHlth=5, PhysHlth=15,
            DiffWalk=1, Smoker=1, PhysActivity=0, Fruits=0, Veggies=1, HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=0,
            Sex=1, Age=11, Education=4, Income=3)


@pytest.fixture(scope="module")
def bundle():
    clf, info = load_final(train_if_missing=False)
    return clf, make_explainer_for(clf), info


def test_saved_info(bundle):
    _, _, info = bundle
    assert info["threshold"] == 0.45
    assert info["feature_order"] == FEATURE_COLUMNS


def test_predictions_and_threshold(bundle):
    low, high = predict_record(*bundle, LOW), predict_record(*bundle, HIGH)
    assert low["probability"] < high["probability"]
    assert low["predicted_class"] == 0 and high["predicted_class"] == 1


def test_shap_is_additive_in_log_odds(bundle):
    r = predict_record(*bundle, HIGH)
    assert abs(r["base_value"] + r["shap_values"].sum() - r["raw_output"]) < 1e-4
    assert len(r["shap_values"]) == 21
    assert len(r["contributions"]) == 21                      # the table lists all 21 features


def test_invalid_input_is_rejected():
    bad = dict(LOW, BMI=500)
    with pytest.raises(ValueError):
        validate_record(bad)
    with pytest.raises(ValueError):
        validate_record({k: v for k, v in LOW.items() if k != "Age"})


def test_dashboard_runs_and_predicts():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    assert not at.exception
    at.selectbox(key="example").select("Example: higher-risk profile").run()
    at.button[0].click().run()
    assert not at.exception
    labels = {m.label: m.value for m in at.metric}
    assert "Model probability" in labels and labels["Model probability"].endswith("%")
    assert any("Class 1" in w.value for w in at.warning)
    at.selectbox(key="example").select("Example: lower-risk profile").run()
    at.button[0].click().run()
    assert any("Class 0" in i.value for i in at.info)
