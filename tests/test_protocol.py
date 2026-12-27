import numpy as np
import pandas as pd
import pytest

from famholdout.metrics import (
    brier_score,
    detection_rate,
    expected_calibration_error,
    explanation_stability,
    false_positives_per_1000,
)
from famholdout.splits import group_holdout_splits, in_distribution_split


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    fam = ["Benign"] * 200 + ["A"] * 50 + ["B"] * 60 + ["C"] * 40
    cat = ["Benign"] * 200 + ["X"] * 110 + ["Y"] * 40
    d = pd.DataFrame({"family": fam, "category": cat, "f": rng.normal(size=350)})
    d["label"] = (d.family != "Benign").astype(int)
    return d


def test_family_never_leaks_into_training(df):
    splits = list(group_holdout_splits(df, "family"))
    assert [s.name for s in splits] == ["A", "B", "C"]
    for s in splits:
        train_fams = set(df.family[s.train_idx])
        test_mal = df.iloc[s.test_idx].query("label == 1")
        assert s.name not in train_fams
        assert set(test_mal.family) == {s.name}
        assert len(test_mal) == (df.family == s.name).sum()
        assert not set(s.train_idx) & set(s.test_idx)


def test_benign_test_set_is_identical_across_splits(df):
    tests = [frozenset(i for i in s.test_idx if df.label[i] == 0) for s in group_holdout_splits(df, "family")]
    assert len(set(tests)) == 1 and len(tests[0]) == 40
    ind = in_distribution_split(df)
    assert frozenset(i for i in ind.test_idx if df.label[i] == 0) == tests[0]


def test_category_holdout_withholds_all_member_families(df):
    s = next(iter(group_holdout_splits(df, "category")))
    assert s.name == "X" and not {"A", "B"} & set(df.family[s.train_idx])


def test_in_distribution_split_contains_every_family(df):
    s = in_distribution_split(df)
    assert set(df.family[s.train_idx]) == set(df.family[s.test_idx]) == {"Benign", "A", "B", "C"}


def test_rates():
    assert detection_rate(np.array([0.9, 0.6, 0.4, 0.5])) == 0.75
    assert false_positives_per_1000(np.array([0.1] * 998 + [0.7, 0.5])) == pytest.approx(2.0)


def test_calibration_metrics():
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y, y.astype(float)) == 0
    assert brier_score(y, y.astype(float)) == 0
    # Always says 0.75 while half are positive: gap of 0.25.
    assert expected_calibration_error(y, np.full(4, 0.75)) == pytest.approx(0.25)
    assert brier_score(y, np.full(4, 0.5)) == pytest.approx(0.25)


def test_explanation_stability():
    a = np.array([5.0, 4, 3, 2, 1, 0.5, 0.1])
    same = explanation_stability(a, a * 2, top_k=3)
    assert same["spearman"] == pytest.approx(1.0) and same["top_k_jaccard"] == 1.0
    rev = explanation_stability(a, a[::-1], top_k=3)
    assert rev["spearman"] == pytest.approx(-1.0) and rev["top_k_jaccard"] == 0.0
