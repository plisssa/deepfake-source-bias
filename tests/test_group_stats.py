"""Медианы групп признаков: повторные выборки, поправка Холма и опубликованные таблицы."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from scripts.group_stats import (
    FOLDERS,
    GROUPS,
    PAIRED,
    RESULTS,
    draw,
    group_of,
    replicate,
    sign_changes,
    summarize,
    two_sided_p,
    weighted_aucs,
)


@pytest.fixture(scope="module")
def benchmark():
    return pd.read_csv(RESULTS / "feature-benchmark.csv")


def test_every_feature_has_a_group(benchmark):
    features = sorted(benchmark["feature"].unique())
    groups = pd.Series([group_of(f) for f in features]).value_counts()
    expected = {"color": 3, "spectral": 5, "gradient": 4, "texture": 6, "noise": 3, "ela": 1}
    assert groups.to_dict() == expected | {"combined": 3}


def test_weighted_aucs_equal_repeated_samples():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200) + 0.3 * y, 1)  # с совпадающими оценками
    weights = draw(y, None, 3, rng)
    assert (weights[:, y == 1].sum(axis=1) == y.sum()).all()
    for w, auc in zip(weights.astype(int), weighted_aucs(y, s, weights)):
        assert auc == pytest.approx(roc_auc_score(np.repeat(y, w), np.repeat(s, w)))


def test_frames_are_drawn_together():
    frames = np.array([0, 1, 2, 2, 0, 1])
    weights = draw(np.array([0, 0, 0, 1, 1, 1]), frames, 20, np.random.default_rng(0))
    assert (weights[:, :3] == weights[:, [4, 5, 3]]).all()
    assert (weights.sum(axis=1) == 6).all()


def test_split_configurations_share_resamples():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 40)
    scores = rng.random((4, 80)) + 0.2 * y
    whole = replicate((y, scores, None, 300, 42))
    parts = [replicate((y, scores[i : i + 2], None, 300, 42)) for i in (0, 2)]
    np.testing.assert_array_equal(whole, np.hstack(parts))


def test_two_sided_p():
    assert two_sided_p(np.ones(99)) == pytest.approx(0.02)
    assert two_sided_p(np.r_[np.ones(50), -np.ones(50)]) == 1.0


def test_summary_orders_groups_and_corrects_p():
    groups = np.array(GROUPS)
    auc = np.linspace(0.9, 0.6, len(groups))
    reps = auc + np.random.default_rng(0).normal(0, 0.001, (400, 1))
    medians, differences = summarize(auc, reps, groups)
    assert [m["group"] for m in medians] == ["all", *GROUPS]
    assert len(differences) == 21
    assert all(d["difference"] > 0 for d in differences)
    assert all(d["p_holm"] == pytest.approx(21 * 2 / 401) for d in differences)


def test_published_tables_agree(benchmark):
    medians = pd.read_csv(RESULTS / "group-medians.csv")
    differences = pd.read_csv(RESULTS / "group-differences.csv")
    runs = {(c, "class") for c in FOLDERS} | {(c, "frame") for c in PAIRED}
    assert set(zip(medians["condition"], medians["resampling"])) == runs
    assert len(medians) == 8 * len(runs)
    assert len(differences) == 21 * len(runs)
    assert (
        (medians["ci_low"] <= medians["median"]) & (medians["median"] <= medians["ci_high"])
    ).all()
    benchmark = benchmark.assign(group=benchmark["feature"].map(group_of))
    for row in medians.itertuples():
        values = benchmark[benchmark["condition"] == row.condition]
        if row.group != "all":
            values = values[values["group"] == row.group]
        assert row.configs == len(values)
        assert row.median == pytest.approx(values["roc_auc"].median(), abs=2e-6)


@pytest.mark.parametrize(
    "condition, changed",
    [("G-vae", []), ("G-img2img", []), ("G-inpaint", ["col1"]), ("G-stylegan", [])],
)
def test_spectral_and_color_order_without_one_family(benchmark, condition, changed):
    rows = benchmark[benchmark["condition"] == condition]
    auc, features = rows["roc_auc"].to_numpy(), rows["feature"].to_numpy()
    assert sign_changes(auc, features, "spectral", "color") == changed
