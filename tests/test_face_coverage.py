"""Доля лица во фрагменте: геометрия, привязка к исходным файлам и опубликованные таблицы."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from scripts.face_coverage import (
    RESULTS,
    coverage,
    find_faces,
    match_originals,
    rank,
    subsets,
    weighted_auc,
)


@pytest.mark.parametrize(
    "face, expected",
    [
        ((128, 128, 256, 256), 1.0),  # ровно центральный фрагмент кадра 512×512
        ((0, 0, 128, 128), 0.0),  # касается угла, но не пересекает
        ((64, 128, 128, 256), 0.5),
        ((0, 0, 512, 512), 0.25),
    ],
)
def test_coverage(face, expected):
    assert coverage(face, 512, 512) == pytest.approx(expected)


def test_match_originals_checks_index_and_name():
    files = [Path("wiki/01/b.jpg"), Path("wiki/00/c.jpg"), Path("wiki/00/a.png")]
    assert match_originals(["000001_c.jpg"], files) == {1: Path("wiki/00/c.jpg")}
    with pytest.raises(ValueError):
        match_originals(["000001_b.jpg"], files)
    with pytest.raises(ValueError):
        match_originals(["000009_a.jpg"], files)


def test_find_faces_merges_scales_and_restores_coordinates():
    class Detector:
        """Одно лицо в центральной четверти кадра на любом масштабе."""

        def setInputSize(self, size):
            self.size = size

        def detect(self, img):
            w, h = self.size
            return 1, np.array([[w / 4, h / 4, w / 2, h / 2, *[0] * 10, 0.9]])

    faces = find_faces(np.zeros((900, 600, 3), np.uint8), Detector())
    assert len(faces) == 1
    assert faces[0][1] == pytest.approx((150, 225, 300, 450), abs=2)


def test_weighted_auc_equals_repeated_sample():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.random(300) + 0.3 * y, 1)  # с совпадающими оценками
    w = rng.integers(0, 4, 300)
    expected = roc_auc_score(np.repeat(y, w), np.repeat(s, w))
    assert weighted_auc(y, rank(s), w) == pytest.approx(expected)


def test_published_tables_agree():
    table = pd.read_csv(RESULTS / "face-coverage.csv")
    auc = pd.read_csv(RESULTS / "face-subsets.csv")
    real = table["source"] == "wiki"
    assert (real.sum(), (~real).sum()) == (2816, 3151)
    assert not table.duplicated(["source", "index"]).any()
    assert len(auc) == 75 * 4 * 3
    for subset, mask in subsets(table).items():
        rows = auc[(auc["branch"] == "all") & (auc["subset"] == subset)]
        assert set(rows["n_synthetic"]) == {int((mask & ~real).sum())}
        assert set(rows["n_real"]) == {int((mask & real).sum())}
