"""Data preparation and splits: the counts must equal the ones printed in the report."""
import pytest

from src.config import FEATURE_COLUMNS
from src.data import (class_table, conflicting_groups, load_raw, prepare_binary, shared_patterns, train_test,
                      train_validation)
from src.modeling import ros_counts
from src.report_values import REPORT_COUNTS as R


@pytest.fixture(scope="module")
def df():
    return prepare_binary()


def test_raw_file_shape():
    raw = load_raw()
    assert raw.shape == (253680, 22)
    assert raw.isna().sum().sum() == 0


def test_cleaned_counts(df):
    assert len(df) == R["rows"]
    assert int((df["y"] == 0).sum()) == R["no_diabetes"]
    assert int((df["y"] == 1).sum()) == R["diabetes"]
    assert list(df.columns[:-1]) == FEATURE_COLUMNS and df.columns[-1] == "y"


def test_conflicting_label_groups(df):
    assert len(conflicting_groups(df)) == R["conflicting_groups"]


def test_group_split_counts_and_no_shared_patterns(df):
    X_tr, X_te, y_tr, y_te = train_test(df, "group")
    t = class_table(y_tr, y_te).set_index("partition")
    assert (t.loc["Training", "records"], t.loc["Testing", "records"]) == (R["train"], R["test"])
    assert (t.loc["Training", "no_diabetes"], t.loc["Training", "diabetes"]) == (R["train_no"], R["train_yes"])
    assert (t.loc["Testing", "no_diabetes"], t.loc["Testing", "diabetes"]) == (R["test_no"], R["test_yes"])
    assert shared_patterns(X_tr, X_te) == 0


def test_plain_stratified_split_has_same_counts_but_shares_patterns(df):
    """Why the default is 'group': a plain stratified row split gives the same counts but leaks feature patterns."""
    X_tr, X_te, y_tr, y_te = train_test(df, "stratified")
    assert len(X_te) == R["test"]
    assert shared_patterns(X_tr, X_te) > 0


def test_validation_split_sizes(df):
    X_tr, _, y_tr, _ = train_test(df, "group")
    X_sub, X_val, _, _ = train_validation(X_tr, y_tr)
    assert (len(X_sub), len(X_val)) == (R["inner_train"], R["inner_val"])


def test_ros_counts(df):
    _, _, y_tr, _ = train_test(df, "group")
    c = ros_counts(y_tr)
    assert c["after"]["diabetes"] == R["ros_diabetes"] and c["after"]["total"] == R["ros_total"]
