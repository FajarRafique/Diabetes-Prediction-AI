"""
01_eda.py - Exploratory data analysis (report section 3.2). Writes everything to Results/EDA/.

Run:  python 01_eda.py
Covers: dimensions, data types, descriptive statistics, target distribution, feature distributions,
correlation heatmap, duplicates, missing values, valid ranges, IQR outliers, conflicting labels.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import plotting
from src.config import EDA_DIR, FEATURE_COLUMNS, FEATURES, TARGET
from src.data import conflicting_groups, drop_exact_duplicates, load_raw, to_binary


def main():
    plotting.setup()
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()

    # ---- 1. dimensions, types, descriptive statistics --------------------------------------
    overview = [f"rows: {len(raw):,}", f"columns: {raw.shape[1]} ({len(FEATURE_COLUMNS)} predictors + target {TARGET})",
                "", "data types:", raw.dtypes.astype(str).to_string()]
    (EDA_DIR / "dataset_overview.txt").write_text("\n".join(overview), encoding="utf-8")
    raw.describe().T.round(3).to_csv(EDA_DIR / "descriptive_statistics.csv")

    # ---- 2. target distribution (original 3 classes, then binary) --------------------------
    counts3 = raw[TARGET].value_counts().sort_index()
    binary_all = to_binary(raw)
    dedup = drop_exact_duplicates(binary_all)
    counts2 = dedup["y"].value_counts().sort_index()
    pd.DataFrame({"class": ["0 no diabetes", "1 prediabetes", "2 diabetes"], "records": counts3.values,
                  "percent": (100 * counts3 / counts3.sum()).round(2).values}
                 ).to_csv(EDA_DIR / "target_distribution_original.csv", index=False)
    pd.DataFrame({"class": ["0 no diabetes", "1 diabetes"], "records": counts2.values,
                  "percent": (100 * counts2 / counts2.sum()).round(2).values}
                 ).to_csv(EDA_DIR / "target_distribution_binary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(["No diabetes", "Prediabetes", "Diabetes"], counts3.values, color=[plotting.BLUE, plotting.GREY, plotting.ORANGE])
    axes[0].set_title("Original target (Diabetes_012)")
    axes[1].bar(["No diabetes", "Diabetes"], counts2.values, color=[plotting.BLUE, plotting.ORANGE])
    axes[1].set_title("Binary target after cleaning")
    for ax, vals in zip(axes, [counts3.values, counts2.values]):
        ax.set_ylabel("records")
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:,}\n({100 * v / vals.sum():.1f}%)", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, vals.max() * 1.22)
        ax.grid(axis="x", visible=False)
    plotting.save(fig, EDA_DIR / "target_distribution.png")

    # ---- 3. feature distributions ----------------------------------------------------------
    fig, axes = plt.subplots(5, 5, figsize=(16, 12))
    for ax, col in zip(axes.ravel(), FEATURE_COLUMNS):
        s = raw[col]
        if FEATURES[col][0] == "numeric":
            ax.hist(s, bins=30, color=plotting.BLUE)
        else:
            vc = s.value_counts().sort_index()
            ax.bar(vc.index.astype(str), vc.values, color=plotting.BLUE)
        ax.set_title(col, fontsize=10)
        ax.tick_params(labelsize=7)
        ax.grid(axis="x", visible=False)
    for ax in axes.ravel()[len(FEATURE_COLUMNS):]:
        ax.axis("off")
    fig.suptitle("Feature distributions (original data)", fontweight="bold")
    fig.tight_layout()
    plotting.save(fig, EDA_DIR / "feature_distributions.png")

    # ---- 4. correlation heatmap ------------------------------------------------------------
    corr = dedup[FEATURE_COLUMNS + ["y"]].rename(columns={"y": "Diabetes"}).corr()
    corr.round(3).to_csv(EDA_DIR / "correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.values, cmap=plotting.DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson correlation")
    ax.set_title("Feature correlation heatmap (cleaned data)")
    plotting.save(fig, EDA_DIR / "correlation_heatmap.png")
    top = corr["Diabetes"].drop("Diabetes").sort_values(key=np.abs, ascending=False).round(3)
    top.to_csv(EDA_DIR / "correlation_with_target.csv", header=["correlation_with_diabetes"])

    # ---- 5. duplicates, missing values, valid ranges ---------------------------------------
    n_pre = int((raw[TARGET] == 1).sum())
    after_pre = len(binary_all)
    summary = pd.DataFrame([
        ("original records", len(raw)),
        ("prediabetes records removed", n_pre),
        ("records after removing prediabetes", after_pre),
        ("exact duplicate rows removed", after_pre - len(dedup)),
        ("records after removing duplicates", len(dedup)),
        ("missing values (original data)", int(raw.isna().sum().sum())),
        ("feature patterns with conflicting labels", len(conflicting_groups(dedup))),
    ], columns=["item", "value"])
    summary.to_csv(EDA_DIR / "cleaning_summary.csv", index=False)

    ranges = []
    for col in FEATURE_COLUMNS:
        _, lo, hi, _ = FEATURES[col]
        bad = int(((raw[col] < lo) | (raw[col] > hi)).sum())
        ranges.append((col, lo, hi, raw[col].min(), raw[col].max(), bad))
    pd.DataFrame(ranges, columns=["feature", "valid_min", "valid_max", "observed_min", "observed_max",
                                  "out_of_range_rows"]).to_csv(EDA_DIR / "valid_ranges.csv", index=False)

    # ---- 6. IQR outliers (BMI, MentHlth, PhysHlth) -------------------------------------------
    rows = []
    for col in ["BMI", "MentHlth", "PhysHlth"]:
        q1, q3 = dedup[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((dedup[col] < lo) | (dedup[col] > hi)).sum())
        rows.append((col, q1, q3, iqr, lo, hi, n_out, round(100 * n_out / len(dedup), 2)))
    pd.DataFrame(rows, columns=["feature", "Q1", "Q3", "IQR", "lower_fence", "upper_fence", "outliers", "percent"]
                 ).to_csv(EDA_DIR / "outliers_iqr.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, col in zip(axes, ["BMI", "MentHlth", "PhysHlth"]):
        ax.boxplot(dedup[col], patch_artist=True, boxprops=dict(facecolor="#cfe1f7", color=plotting.BLUE),
                   medianprops=dict(color=plotting.ORANGE, linewidth=2), flierprops=dict(markersize=2, markerfacecolor=plotting.GREY,
                                                                                    markeredgecolor=plotting.GREY))
        ax.set_title(col)
        ax.set_xticks([])
    fig.suptitle("IQR outlier check (outliers are kept, not removed)", fontweight="bold")
    plotting.save(fig, EDA_DIR / "outliers_boxplots.png")

    # ---- 7. conflicting labels -------------------------------------------------------------
    conf = conflicting_groups(dedup)
    conf.to_csv(EDA_DIR / "conflicting_labels.csv", index=False)

    print(summary.to_string(index=False))
    print(f"\nEDA files written to {EDA_DIR}")


if __name__ == "__main__":
    main()
