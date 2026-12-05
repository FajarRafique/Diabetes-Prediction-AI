"""
app.py - Streamlit dashboard: enter the 21 survey answers, get the model's probability, the class at the
saved threshold (0.45), a SHAP waterfall and a contribution table.   Run:  streamlit run app.py

Academic prototype only - NOT a medical diagnostic device.
"""
import pandas as pd
import streamlit as st

from src.config import (CODED_LABELS, FEATURE_GROUPS, FEATURES, YESNO)
from src.explain import waterfall_figure
from src.inference import load_final, make_explainer_for, predict_record, readable_value

st.set_page_config(page_title="Explainable Diabetes Prediction", page_icon="🩺", layout="wide")

# ---------------------------------------------------------------- example profiles for the demo
LOW = dict(HighBP=0, HighChol=0, CholCheck=1, BMI=23.0, Stroke=0, HeartDiseaseorAttack=0, GenHlth=2, MentHlth=0, PhysHlth=0,
           DiffWalk=0, Smoker=0, PhysActivity=1, Fruits=1, Veggies=1, HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=0,
           Sex=0, Age=4, Education=6, Income=8)
HIGH = dict(HighBP=1, HighChol=1, CholCheck=1, BMI=34.0, Stroke=0, HeartDiseaseorAttack=1, GenHlth=4, MentHlth=5, PhysHlth=15,
            DiffWalk=1, Smoker=1, PhysActivity=0, Fruits=0, Veggies=1, HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=0,
            Sex=1, Age=11, Education=4, Income=3)


@st.cache_resource(show_spinner="Loading the model (trains it once if models/ is empty)...")
def get_model():
    clf, info = load_final()
    return clf, make_explainer_for(clf), info


clf, explainer, info = get_model()
EXAMPLES = {"Typical respondent (training medians)": {c: info["feature_defaults"][c] for c in info["feature_order"]},
            "Example: lower-risk profile": LOW, "Example: higher-risk profile": HIGH}


def key(feature):
    return f"in_{feature}"


def load_example():
    for c, v in EXAMPLES[st.session_state["example"]].items():
        st.session_state[key(c)] = float(v) if FEATURES[c][0] == "numeric" else int(round(v))
    st.session_state.pop("result", None)


if "example" not in st.session_state:
    st.session_state["example"] = next(iter(EXAMPLES))
    load_example()

# ---------------------------------------------------------------- header and sidebar
st.title("Explainable Diabetes Prediction")
st.caption("XGBoost + Random Over-Sampling, decision threshold chosen on a validation set, explained with SHAP. "
           "Trained on the CDC BRFSS 2015 Diabetes Health Indicators survey data.")
st.warning("Academic prototype - **not a medical diagnostic device**. A positive prediction only means the answers resemble "
           "those of survey respondents who reported diabetes; it does not mean the person has diabetes.")

with st.sidebar:
    st.header("About this model")
    t = info["test_metrics"]
    st.metric("Decision threshold", f"{info['threshold']:.2f}")
    st.write(f"On the untouched test set at this threshold:")
    st.write(f"- Accuracy **{100 * t['accuracy']:.1f}%**\n- Precision **{100 * t['precision']:.1f}%**\n"
             f"- Recall **{100 * t['recall']:.1f}%**\n- F1-score **{100 * t['f1']:.1f}%**\n- ROC-AUC **{100 * t['roc_auc']:.1f}%**")
    st.caption(f"Precision below 50% means most positive predictions are false alarms. Train/test split: {info['split_mode']}.")
    st.selectbox("Start from", list(EXAMPLES), key="example", on_change=load_example,
                 help="Fills the form with a typical respondent or one of two example profiles.")


# ---------------------------------------------------------------- the form
def field(feature):
    kind, lo, hi, question = FEATURES[feature]
    if feature in CODED_LABELS:
        labels = CODED_LABELS[feature]
        return st.selectbox(question, list(labels), format_func=labels.get, key=key(feature))
    if kind == "binary":
        return st.selectbox(question, [0, 1], format_func=YESNO.get, key=key(feature))
    if feature == "BMI":
        return st.number_input(question, min_value=float(lo), max_value=float(hi), step=0.5, format="%.1f", key=key(feature))
    return st.slider(question, int(lo), int(hi), key=key(feature))


with st.form("patient_form"):
    cols = st.columns(len(FEATURE_GROUPS))
    for col, (group, feats) in zip(cols, FEATURE_GROUPS.items()):
        with col:
            st.subheader(group)
            for f in feats:
                field(f)
    submitted = st.form_submit_button("Predict", type="primary", width="stretch")

if submitted:
    record = {c: st.session_state[key(c)] for c in info["feature_order"]}
    st.session_state["result"] = predict_record(clf, explainer, info, record)

# ---------------------------------------------------------------- the result
res = st.session_state.get("result")
if res is None:
    st.info("Fill in the form (or pick an example in the sidebar) and press **Predict**.")
else:
    positive = res["predicted_class"] == 1
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Prediction")
        st.metric("Model probability", f"{100 * res['probability']:.1f}%")
        st.progress(min(max(res["probability"], 0.0), 1.0))
        if positive:
            st.warning(f"**Class 1 - diabetes-like profile** (probability ≥ {res['threshold']:.2f})")
        else:
            st.info(f"**Class 0 - no-diabetes profile** (probability < {res['threshold']:.2f})")
        st.caption("The probability is the model's score, not a calibrated clinical risk: oversampling during training "
                   "pushes the scores upwards, which is why the threshold is 0.45 and not 0.50.")
    with right:
        st.subheader("Why? SHAP waterfall")
        labels = {c: f"{c} = {readable_value(c, res['row'][c])}" for c in info["feature_order"]}
        st.pyplot(waterfall_figure(res["base_value"], res["shap_values"], res["row"], top=10, labels=labels), clear_figure=True)
        st.caption("Orange bars push the model output up (towards diabetes), blue bars push it down. Values are in the model's raw "
                   "output (log-odds), **not** percentage points of probability. They describe this model, not causes.")

    st.subheader("Feature contributions")
    table = res["contributions"].copy()
    table["answer"] = [readable_value(f, v) for f, v in zip(table["feature"], table["value"])]
    table = table[["feature", "answer", "shap_log_odds", "effect"]].rename(columns={"shap_log_odds": "SHAP (log-odds)"})
    st.dataframe(table.style.format({"SHAP (log-odds)": "{:+.3f}"}), width="stretch", hide_index=True)
    st.caption(f"base value {res['base_value']:+.2f} + sum of contributions {res['shap_values'].sum():+.2f} = raw output "
               f"{res['raw_output']:+.2f}  →  probability {100 * res['probability']:.1f}%")
