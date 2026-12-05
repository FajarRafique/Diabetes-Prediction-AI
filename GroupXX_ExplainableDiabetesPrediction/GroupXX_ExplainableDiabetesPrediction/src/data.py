"""
data.py - load, validate, convert the target to binary, remove duplicates, split.

The numbers printed by `python 01_eda.py` must equal the report (section 2.3):
253,680 rows -> 249,049 without prediabetes -> 225,152 after removing 23,897 exact duplicates.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (DATA_PATH, FEATURE_COLUMNS, SEED, SPLIT_MODE, TARGET, TEST_SIZE, VAL_SIZE,
                     VAL_SPLIT_MODE)


# ------------------------------------------------------------------ loading
def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """Read the CSV and run basic sanity checks. Fails loudly if something is off."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\nDownload 'diabetes_012_health_indicators_BRFSS2015.csv' from "
            "https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset and put it in data/.")
    df = pd.read_csv(path)
    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Columns missing from the CSV: {missing_cols}")
    if df[FEATURE_COLUMNS + [TARGET]].isna().any().any():
        raise ValueError("The CSV contains missing values (the original file has none).")
    if not set(df[TARGET].unique()) <= {0, 1, 2}:
        raise ValueError(f"Unexpected values in {TARGET}: {sorted(df[TARGET].unique())}")
    return df


# ------------------------------------------------------------------ cleaning steps (report 2.1 / 2.3)
def to_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Drop prediabetes (1); map 0 -> 0 (no diabetes) and 2 -> 1 (diabetes). Column `y` is the label."""
    out = df[df[TARGET] != 1].copy()
    out["y"] = (out[TARGET] == 2).astype(int)
    return out.drop(columns=TARGET)


def drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows whose 21 features AND label are identical to an earlier row."""
    return df.drop_duplicates().reset_index(drop=True)


def feature_groups(df: pd.DataFrame) -> np.ndarray:
    """Integer id of each row's feature pattern: rows with identical 21 answers share an id."""
    hashed = pd.util.hash_pandas_object(df[FEATURE_COLUMNS], index=False)
    return pd.factorize(hashed)[0]


def conflicting_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Feature patterns that occur with both labels (report 2.3: 1,536 patterns)."""
    g = feature_groups(df)
    n_labels = pd.Series(df["y"].values).groupby(g).nunique()
    return pd.DataFrame({"group": n_labels[n_labels > 1].index})


def prepare_binary(df_raw: pd.DataFrame = None) -> pd.DataFrame:
    """Raw CSV -> cleaned binary data set (225,152 rows, 21 features + y)."""
    df_raw = load_raw() if df_raw is None else df_raw
    return drop_exact_duplicates(to_binary(df_raw))


# ------------------------------------------------------------------ splitting
def _group_aware_split(X, y, test_size, seed):
    """
    Stratified AND group-aware split with exactly the class counts of a plain stratified split.
      1. whole feature patterns (groups of identical rows) are assigned to train or test, stratified
         by the group's label, so a pattern is never on both sides - conflicting-label patterns stay
         together on whichever side they land;
      2. the class counts of the test side are then trimmed / topped up to exactly those of an
         ordinary stratified split by moving single-row patterns, which keeps the split group-aware.
    """
    y = np.asarray(y)
    gid = feature_groups(X)
    n = len(y)

    _, te_ref = train_test_split(np.arange(n), test_size=test_size, stratify=y, random_state=seed)
    target = {c: int((y[te_ref] == c).sum()) for c in (0, 1)}      # test rows wanted per class

    groups = pd.DataFrame({"gid": gid, "y": y}).groupby("gid")["y"].agg(["size", "max"])
    g_train, g_test = train_test_split(groups.index.values, test_size=test_size,
                                       stratify=groups["max"].values, random_state=seed)
    in_test = np.isin(gid, g_test)

    row_size = groups["size"].reindex(gid).values
    rng = np.random.default_rng(seed)
    for cls in (0, 1):
        diff = int((in_test & (y == cls)).sum()) - target[cls]
        if diff > 0:       # too many in test: send some single-row patterns back to training
            pool = np.where(in_test & (y == cls) & (row_size == 1))[0]
            in_test[rng.choice(pool, size=diff, replace=False)] = False
        elif diff < 0:     # too few in test: take some single-row patterns from training
            pool = np.where(~in_test & (y == cls) & (row_size == 1))[0]
            in_test[rng.choice(pool, size=-diff, replace=False)] = True
    return np.where(~in_test)[0], np.where(in_test)[0]


def split_pair(X, y, test_size, mode="stratified", seed=SEED):
    """
    Split into two parts, stratified by the label. Returns (X_a, X_b, y_a, y_b).
      mode="stratified": ordinary stratified row split.
      mode="group":      stratified AND group-aware - no feature pattern appears in both parts.
    """
    if mode == "stratified":
        return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    if mode != "group":
        raise ValueError("mode must be 'stratified' or 'group'")
    X = X.reset_index(drop=True)
    y = np.asarray(y)
    a, b = _group_aware_split(X, y, test_size, seed)
    return X.iloc[a], X.iloc[b], y[a], y[b]


def train_test(df: pd.DataFrame, mode=SPLIT_MODE):
    """70 / 30 split of the cleaned data. Returns X_train, X_test, y_train, y_test."""
    X, y = df[FEATURE_COLUMNS], df["y"]
    X_tr, X_te, y_tr, y_te = split_pair(X, y.values, TEST_SIZE, mode)
    return X_tr, X_te, pd.Series(y_tr, index=X_tr.index), pd.Series(y_te, index=X_te.index)


def train_validation(X_train, y_train, mode=VAL_SPLIT_MODE):
    """
    Inner split of the TRAINING set for the threshold search (report 3.6): 126,084 / 31,522 rows.
    The report states this split is stratified but not group-aware, so that is the default.
    """
    X_a, X_b, y_a, y_b = split_pair(X_train, np.asarray(y_train), VAL_SIZE, mode)
    return X_a, X_b, pd.Series(y_a, index=X_a.index), pd.Series(y_b, index=X_b.index)


def shared_patterns(X_a, X_b) -> int:
    """How many distinct feature patterns appear in both parts (0 for a group-aware split)."""
    ga = set(pd.util.hash_pandas_object(X_a[FEATURE_COLUMNS], index=False))
    gb = set(pd.util.hash_pandas_object(X_b[FEATURE_COLUMNS], index=False))
    return len(ga & gb)


def class_table(y_train, y_test) -> pd.DataFrame:
    """Class counts per partition (report 2.6)."""
    rows = []
    for name, y in [("Training", y_train), ("Testing", y_test)]:
        y = np.asarray(y)
        rows.append({"partition": name, "records": len(y), "no_diabetes": int((y == 0).sum()),
                     "diabetes": int((y == 1).sum())})
    return pd.DataFrame(rows)
