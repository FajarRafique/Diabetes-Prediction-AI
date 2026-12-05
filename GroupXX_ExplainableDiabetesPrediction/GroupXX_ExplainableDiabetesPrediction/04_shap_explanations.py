"""
04_shap_explanations.py - SHAP explanations (report 3.7 and 4.3). Writes Results/SHAP/.

Run:  python 04_shap_explanations.py        (needs models/ from 03_threshold_and_final_model.py)
Makes: summary (beeswarm) plot, mean-|SHAP| importance bar, one waterfall plot, tables as CSV.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src import plotting
from src.config import FEATURE_COLUMNS, MODELS_DIR, SEED, SHAP_DIR
from src.data import prepare_binary, train_test
from src.explain import base_value, contribution_table, importance_table, make_explainer, shap_matrix, waterfall_figure

SAMPLE_SIZE = 2000       # rows of the test set that are explained (TreeExplainer is fast; this keeps the plots readable)


def main():
    plotting.setup()
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    info = json.loads((MODELS_DIR / "final_model_info.json").read_text(encoding="utf-8"))
    clf = XGBClassifier()
    clf.load_model(str(MODELS_DIR / "final_xgb_model.json"))

    _, X_test, _, y_test = train_test(prepare_binary(), info["split_mode"])
    sample = X_test.sample(SAMPLE_SIZE, random_state=SEED)
    explainer = make_explainer(clf)
    values = shap_matrix(explainer, sample)
    base = base_value(explainer)
    proba = clf.predict_proba(sample[FEATURE_COLUMNS])[:, 1]
    raw = clf.predict(sample[FEATURE_COLUMNS], output_margin=True)
    print(f"explained {len(sample):,} test rows; base value {base:.3f} (log-odds)")
    print(f"additivity check: max |base + sum(SHAP) - raw output| = {np.abs(base + values.sum(axis=1) - raw).max():.2e}")

    imp = importance_table(values)
    imp.to_csv(SHAP_DIR / "shap_feature_importance.csv", index=False)
    print("\ntop features by mean |SHAP|:")
    print(imp.head(8).round(3).to_string(index=False))

    # ---- summary (beeswarm) plot, blue-grey-orange colours ----------------------------------
    plt.figure(figsize=(9, 7.5))
    shap.summary_plot(values, sample[FEATURE_COLUMNS], cmap=plotting.DIVERGING, show=False, max_display=21)
    plt.title("SHAP summary: effect of each feature on the raw model output")
    plt.xlabel("SHAP value (log-odds; right = pushes towards diabetes)")
    plt.savefig(SHAP_DIR / "shap_summary_plot.png")
    plt.close()

    # ---- importance bar ---------------------------------------------------------------------
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["mean_abs_shap"], color=plotting.BLUE)
    ax.set_xlabel("mean |SHAP value| (log-odds)")
    ax.set_title("Global feature importance (top 15)")
    ax.grid(axis="y", visible=False)
    plotting.save(fig, SHAP_DIR / "shap_feature_importance.png")

    # ---- waterfall for one record: the median-probability record among predicted positives -----
    positives = np.where(proba >= info["threshold"])[0]
    pick = positives[np.argsort(proba[positives])[len(positives) // 2]]
    row = sample.iloc[pick]
    fig = waterfall_figure(base, values[pick], row, top=10,
                           title=f"SHAP waterfall for one test record (predicted probability {proba[pick]:.2f})")
    plotting.save(fig, SHAP_DIR / "shap_waterfall_example.png")
    contribution_table(values[pick], row).round(4).to_csv(SHAP_DIR / "shap_waterfall_example_table.csv", index=False)

    pd.DataFrame(values, columns=FEATURE_COLUMNS, index=sample.index).round(5).to_csv(SHAP_DIR / "shap_values_sample.csv")
    print(f"\nresults written to {SHAP_DIR}")


if __name__ == "__main__":
    main()
