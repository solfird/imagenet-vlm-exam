"""Wiring that puts Inception-BN through post_numbers.py and thinking_numbers.compare without touching numbers.json."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from inception_bn_numbers import flip, on_sample, with_cnns
from thinking_numbers import compare


def test_on_sample_keeps_sample_test_a_rows_and_names_the_answer_pred():
    rows = [{"path": "a", "set": "testA", "label": 1, "top5": [1, 2, 3, 4, 5]},
            {"path": "b", "set": "testA", "label": 2, "top5": [9, 2, 3, 4, 5]},
            {"path": "c", "set": "design", "label": 2, "top5": [2, 2, 3, 4, 5]}]
    out = on_sample(rows, {"b", "c"})
    assert out == [{"path": "b", "set": "testA", "label": 2, "pred": 9}]


def test_flip_turns_on_minus_off_into_off_minus_on():
    r = {"top1_off": 70.0, "top1_on": 60.0, "diff": -10.0, "diff_ci": [-12.5, -7.25], "n": 3,
         "right_only_on": 4, "right_only_off": 9}
    assert flip(r) == {"top1_classifier": 70.0, "top1_vlm": 60.0, "diff": 10.0, "diff_ci": [7.25, 12.5], "n": 3,
                       "right_only_vlm": 4, "right_only_classifier": 9}


def test_flip_matches_compare_with_arms_swapped():
    cnn = [{"path": str(i), "set": "testA", "label": 0, "pred": 0 if i % 3 else 1} for i in range(300)]
    vlm = [{"path": str(i), "set": "testA", "label": 0, "pred": 0 if i % 2 else 1, "out_tokens": 5, "finish": "stop"}
           for i in range(300)]
    f = flip(compare(cnn, vlm, n_boot=500))
    assert f["diff"] == round(f["top1_classifier"] - f["top1_vlm"], 2)
    assert f["diff_ci"][0] <= f["diff"] <= f["diff_ci"][1]


def test_with_cnns_adds_a_model_and_can_reset_the_era_flags():
    base = {"x": ("X", 2015, True), "y": ("Y", 2016, True)}
    assert with_cnns(base, "z", ("Z", 2015, True)) == {**base, "z": ("Z", 2015, True)}
    only = with_cnns(base, "z", ("Z", 2015, True), only_era=True)
    assert [k for k, v in only.items() if v[2]] == ["z"] and base["x"][2] is True
