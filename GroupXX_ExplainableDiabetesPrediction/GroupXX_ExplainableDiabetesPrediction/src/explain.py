"""
explain.py - SHAP explanations of the final XGBoost model (report 3.7 and 4.3).

SHAP values here are in the model's RAW output (log-odds), not percentage points of probability:
base value + sum of all contributions = the raw model output for that record.
"""
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from . import plotting
from .config import FEATURE_COLUMNS


def make_explainer(classifier) -> "shap.TreeExplainer":
    """TreeExplainer for the XGBoost classifier (the final step of the pipeline)."""
    return shap.TreeExplainer(classifier)


def shap_matrix(explainer, X: pd.DataFrame) -> np.ndarray:
    """SHAP values, one row per record and one column per feature (log-odds)."""
    values = explainer.shap_values(X[FEATURE_COLUMNS])
    return np.asarray(values)


def base_value(explainer) -> float:
    return float(np.ravel(explainer.expected_value)[0])


def contribution_table(values_row: np.ndarray, x_row: pd.Series) -> pd.DataFrame:
    """Feature, its value and its SHAP contribution, largest effect first."""
    t = pd.DataFrame({"feature": FEATURE_COLUMNS, "value": [x_row[c] for c in FEATURE_COLUMNS], "shap_log_odds": values_row})
    t["effect"] = np.where(t["shap_log_odds"] > 0, "raises risk output", np.where(t["shap_log_odds"] < 0, "lowers risk output", "none"))
    return t.reindex(t["shap_log_odds"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def waterfall_figure(base: float, values_row: np.ndarray, x_row: pd.Series, top: int = 10, title: str = None,
                     labels: dict = None, scale: float = 1.0,  # scale = font size multiplier
                      colors: tuple = (plotting.ORANGE, plotting.BLUE)):
    """
    Waterfall plot: starts at the base value E[f(x)], adds each feature's contribution (largest first),
    ends at f(x). Orange bars push the output up, blue bars push it down. `labels` optionally maps
    a feature name to the text shown next to it (for example "General health = Poor").
    """
    plotting.setup()
    order = np.argsort(-np.abs(values_row))
    shown, rest = order[:top], order[top:]
    names = [(labels or {}).get(FEATURE_COLUMNS[i], f"{FEATURE_COLUMNS[i]} = {x_row[FEATURE_COLUMNS[i]]:g}") for i in shown]
    names = [n.replace("$", r"\$") for n in names]          # matplotlib would read $...$ as maths (income labels)
    vals = [float(values_row[i]) for i in shown]
    if len(rest):
        names.append(f"{len(rest)} other features")
        vals.append(float(values_row[rest].sum()))
    # draw from the biggest effect at the top down to the smallest
    n = len(vals)
    start = base
    fig, ax = plt.subplots(figsize=(8.6, 0.46 * n + 1.5))
    ends = [base]
    up, down = colors
    for k, (name, v) in enumerate(zip(names, vals)):
        y = n - 1 - k
        ax.barh(y, v, left=start, color=up if v >= 0 else down, height=0.62)
        start += v
        ends.append(start)
    lo, hi = min(ends), max(ends)
    pad = 0.12 * (hi - lo + 0.5)
    ax.set_xlim(lo - pad, hi + 0.55 + pad)
    label_x = ax.get_xlim()[1]
    for k, v in enumerate(vals):                       # contribution values in one column on the right
        ax.text(label_x, n - 1 - k, f"{v:+.2f}", va="center", ha="right", fontsize=9 * scale, fontweight="bold",
                color=up if v >= 0 else down)
    ax.set_yticks(range(n), names[::-1], fontsize=9 * scale)
    ax.axvline(base, color=plotting.GREY, ls="--", lw=1)
    ax.axvline(start, color=plotting.INK, lw=1)
    ax.set_xlabel(f"raw model output (log-odds)     dashed line = base value {base:.2f}     solid line = this record f(x) = {start:.2f}",
                  fontsize=9 * scale)
    ax.set_title(title or "SHAP waterfall: how each feature moves this prediction", fontsize=11 * scale)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def importance_table(values: np.ndarray) -> pd.DataFrame:
    """Mean absolute SHAP value per feature (global importance), largest first."""
    t = pd.DataFrame({"feature": FEATURE_COLUMNS, "mean_abs_shap": np.abs(values).mean(axis=0)})
    return t.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
