"""
03_threshold_and_final_model.py - threshold selection and the final model (report 3.6 and 4.2).

Run:  python 03_threshold_and_final_model.py
Writes Results/Threshold_Selection/ and saves the model used by the dashboard to models/.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import plotting
from src.cli import out_dir, parse_args
from src.config import MODELS_DIR, SPLIT_MODE, THRESHOLD_DIR
from src.final_model import save_final, train_final
from src.report_values import REPORT_FINAL, REPORT_FINAL_CM, REPORT_THRESHOLD, REPORT_VALIDATION_F1


def main():
    args = parse_args("Threshold selection and final model")
    out = out_dir(THRESHOLD_DIR, args.split)
    out.mkdir(parents=True, exist_ok=True)
    plotting.setup()

    res = train_final(args.split)
    table, best, f = res["threshold_table"], res["threshold"], res["final"]
    print(f"feature patterns shared by sub-train and validation: {res['shared_train_val']} (stratified, not group-aware, as in the report)")
    print(f"feature patterns shared by train and test:           {res['shared_train_test']}")

    (100 * table.set_index("threshold")).round(2).to_csv(out / "threshold_search.csv")
    pd.DataFrame([{"metric": k, "value_percent": round(100 * f[k], 2)} for k in ("accuracy", "precision", "recall", "f1", "roc_auc")]
                 ).to_csv(out / "final_test_metrics.csv", index=False)
    pd.DataFrame([[f["tn"], f["fp"]], [f["fn"], f["tp"]]], index=["Actual: no diabetes", "Actual: diabetes"],
                 columns=["Predicted: no diabetes", "Predicted: diabetes"]).to_csv(out / "final_confusion_matrix.csv")

    comparison = {"split_mode": args.split, "threshold": {"this_code": best, "report": REPORT_THRESHOLD},
                  "validation_f1_percent": {"this_code": round(100 * table["f1"].max(), 2), "report": REPORT_VALIDATION_F1},
                  "test_percent": {n: {"this_code": round(100 * f[k], 2), "report": r}
                                   for (n, k), r in zip([("accuracy", "accuracy"), ("precision", "precision"), ("recall", "recall"),
                                                         ("f1", "f1"), ("roc_auc", "roc_auc")], REPORT_FINAL)},
                  "confusion": {"this_code": {k: f[k] for k in ("tn", "fp", "fn", "tp")}, "report": REPORT_FINAL_CM}}
    (out / "report_vs_code_final.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    # ---- threshold curve -----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for col, label, color in [("f1", "F1-score", plotting.BLUE), ("precision", "Precision", plotting.ORANGE),
                              ("recall", "Recall", plotting.AQUA)]:
        ax.plot(table["threshold"], 100 * table[col], marker="o", ms=4, lw=2, label=label, color=color)
    ax.axvline(best, color=plotting.GREY, ls="--", lw=1.2)
    ax.annotate(f"best F1 at {best:.2f}\n({100 * table['f1'].max():.2f}%)", (best, 100 * table["f1"].max()),
                xytext=(best + 0.06, 100 * table["f1"].max() + 12), arrowprops=dict(arrowstyle="-", color=plotting.GREY))
    ax.set_xlabel("decision threshold")
    ax.set_ylabel("validation score (%)")
    ax.set_title("Threshold selection on the validation set")
    ax.legend(frameon=False)
    plotting.save(fig, out / "threshold_selection_curve.png")

    # ---- final confusion matrix ----------------------------------------------------------
    cm = np.array([[f["tn"], f["fp"]], [f["fn"], f["tp"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["No diabetes", "Diabetes"])
    ax.set_yticks([0, 1], ["No diabetes", "Diabetes"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.grid(False)
    for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13, color="white" if cm[i, j] > cm.max() / 2 else plotting.INK)
    ax.set_title(f"Final model, test set, threshold {best:.2f}")
    plotting.save(fig, out / "final_confusion_matrix.png")

    # ---- the model the dashboard loads -----------------------------------------------------
    if args.split == SPLIT_MODE:
        save_final(res, MODELS_DIR)
        print(f"model saved to {MODELS_DIR}")
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
