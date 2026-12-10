"""Scoring and interval code behind every number of the post."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from numbers_lib import answer_of, bootstrap, real_correct, val_index


def test_answer_of_cnn_takes_first_of_top5():
    assert answer_of({"top5": [3, 1, 2, 9, 8]}) == 3


def test_answer_of_vlm_takes_pred():
    assert answer_of({"pred": 7}) == 7


def test_answer_of_vlm_without_answer_is_minus_one():
    assert answer_of({"pred": -1}) == -1


def test_val_index_from_path():
    assert val_index("val/ILSVRC2012_val_00000040.JPEG") == 39


def test_real_correct_in_set():
    assert real_correct(5, [2, 5]) is True


def test_real_correct_not_in_set():
    assert real_correct(4, [2, 5]) is False


def test_real_correct_empty_set_is_none():
    assert real_correct(4, []) is None


def test_bootstrap_interval_contains_mean_and_is_deterministic():
    rng_data = np.random.default_rng(0)
    x = (rng_data.random((2, 5000)) < np.array([[0.7], [0.6]])).astype(np.float64)
    a = bootstrap(x, n=2000, seed=1, chunk=500)
    b = bootstrap(x, n=2000, seed=1, chunk=500)
    assert np.array_equal(a, b)
    assert a.shape == (2000, 2)
    means = x.mean(axis=1)
    lo, hi = np.percentile(a, [2.5, 97.5], axis=0)
    assert np.all(lo < means) and np.all(means < hi)
    assert np.all(hi - lo < 0.04)  # about 4 standard errors of 0.0065
