"""
02_compare_models.py - the six model experiments (report 3.5 and 4.1). Writes Results/Model_Comparison/.

Run:  python 02_compare_models.py            (group-aware split, as in the report)
      python 02_compare_models.py --split stratified
Each algorithm (Logistic Regression, Random Forest, XGBoost) is trained twice: baseline and with
Random Over-Sampling (training data only). All six are scored on the same untouched test set at 0.50.
"""
import json
import textwrap
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import plotting
from src.cli import out_dir, parse_args
from src.config import COMPARE_DIR, DEFAULT_THRESHOLD
from src.data import class_table, prepare_binary, shared_patterns, train_test
from src.modeling import build_model, display_name, evaluate, experiment_names, ros_counts
from src.report_values import METRIC_NAMES, REPORT_TABLE2


def main():
    args = parse_args("Six model experiments")
    out = out_dir(COMPARE_DIR, args.split)
    out.mkdir(parents=True, exist_ok=True)
    plotting.setup()

    df = prepare_binary()
    X_train, X_test, y_train, y_test = train_test(df, args.split)
    split_table = class_table(y_train, y_test)
    split_table.to_csv(out / "train_test_split.csv", index=False)
    shared = shared_patterns(X_train, X_test)
    ros = ros_counts(y_train)
    (out / "ros_counts.json").write_text(json.dumps(ros, indent=2), encoding="utf-8")
    print(f"split mode: {args.split}   train {len(X_train):,}  test {len(X_test):,}  "
          f"feature patterns shared by train and test: {shared}")
    print(f"Random Over-Sampling (training only): diabetes {ros['before']['diabetes']:,} -> {ros['after']['diabetes']:,}, "
          f"total {ros['before']['total']:,} -> {ros['after']['total']:,}\n")

    rows, probas = [], {}
    for name in experiment_names():
        t = time.time()
        model = build_model(name).fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        probas[name] = proba
        r = evaluate(y_test, proba, DEFAULT_THRESHOLD)
        rows.append({"Model": name, **{k: round(100 * r[k], 2) for k in ("accuracy", "precision", "recall", "f1", "roc_auc")},
                     "TN": r["tn"], "FP": r["fp"], "FN": r["fn"], "TP": r["tp"]})
        print(f"  {name:<28} acc {100*r['accuracy']:.2f}  prec {100*r['precision']:.2f}  rec {100*r['recall']:.2f}  "
              f"F1 {100*r['f1']:.2f}  AUC {100*r['roc_auc']:.2f}   ({time.time()-t:.0f}s)")
    table = pd.DataFrame(rows).rename(columns={"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                                               "f1": "F1-score", "roc_auc": "ROC-AUC"})
    table.to_csv(out / "model_comparison_table.csv", index=False)

    # ---- this code versus the numbers printed in the report ---------------------------------
    cmp_rows = []
    for _, row in table.iterrows():
        rep = REPORT_TABLE2[row["Model"]]
        for metric, rv in zip(METRIC_NAMES, rep):
            cmp_rows.append({"Model": row["Model"], "Metric": metric, "Report": rv, "This code": row[metric],
                             "Difference": round(row[metric] - rv, 2)})
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(out / "report_vs_code_table2.csv", index=False)
    print(f"\nlargest difference to the report's Table 2: {cmp['Difference'].abs().max():.2f} percentage points "
          f"(mean {cmp['Difference'].abs().mean():.2f})")

    # ---- model comparison chart, sorted by F1 (descending) -----------------------------------
    order = table.sort_values("F1-score", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    width = 0.16
    x = np.arange(len(order))
    colors = [plotting.BLUE, plotting.ORANGE, plotting.AQUA, plotting.YELLOW, plotting.VIOLET]
    for i, (metric, color) in enumerate(zip(METRIC_NAMES, colors)):
        ax.bar(x + (i - 2) * width, order[metric], width, label=metric, color=color)
    ax.set_xticks(x, [textwrap.fill(display_name(m), 17) for m in order["Model"]], fontsize=8)
    ax.set_ylabel("percent")
    ax.set_ylim(0, 100)
    ax.set_title("Model comparison on the test set (threshold 0.50), sorted by F1-score")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    ax.grid(axis="x", visible=False)
    plotting.save(fig, out / "model_comparison_chart.png")

    # ---- confusion matrices -------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, name in zip(axes.ravel(), experiment_names()):
        r = table[table["Model"] == name].iloc[0]
        cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["No diabetes", "Diabetes"])
        ax.set_yticks([0, 1], ["No diabetes", "Diabetes"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(display_name(name), fontsize=9)
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=11,
                        color="white" if cm[i, j] > cm.max() / 2 else plotting.INK)
    fig.suptitle("Confusion matrices of the six experiments (test set)", fontweight="bold")
    fig.tight_layout()
    plotting.save(fig, out / "confusion_matrices.png")

    print(f"\nresults written to {out}")


if __name__ == "__main__":
    main()
