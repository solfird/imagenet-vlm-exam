"""Thinking on against off: pairing, counts and timing behind the thinking numbers of the post."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from thinking_numbers import arm_seconds, compare, cost_per_1000

LOG = """=== 2026-12-10T06:30:44Z Qwen4 thinking off, sample
(EngineCore pid=6262) INFO 12-10 06:34:45 [core.py:460] init engine (profile, create kv cache, warmup model) took 104.33 s
(MainProcess pid=5968) INFO 12-10 06:38:03 [utils.py:753] [shutdown] Process manager: send sigterm to process EngineCore
=== 2026-12-10T06:38:13Z Qwen4 thinking on, sample
(EngineCore pid=7316) INFO 12-10 06:40:32 [core.py:460] init engine (profile, create kv cache, warmup model) took 59.48 s
(MainProcess pid=7154) INFO 12-10 07:06:30 [utils.py:753] [shutdown] Process manager: send sigterm to process EngineCore
=== 2026-12-10T07:06:42Z gemma thinking on, design
=== 2026-12-10T07:10:05Z THINKING DONE
"""


def row(path, label, pred, **kw):
    return {"path": path, "set": "testA", "label": label, "pred": pred, **kw}


def test_arm_seconds_runs_from_engine_ready_to_engine_shutdown():
    s = arm_seconds(LOG)
    assert s[("Qwen4", "off")] == 198  # 06:34:45 to 06:38:03
    assert s[("Qwen4", "on")] == 1558  # 06:40:32 to 07:06:30


def test_arm_seconds_times_the_last_arm_of_a_log_without_a_closing_stage():
    log = LOG.split("=== 2026-12-10T07:06:42Z")[0]
    assert arm_seconds(log)[("Qwen4", "on")] == 1558


def test_arm_seconds_skips_design_stages():
    assert all(arm == "off" or arm == "on" for _, arm in arm_seconds(LOG))
    assert ("gemma", "on") not in arm_seconds(LOG)


def test_arm_seconds_refuses_an_arm_without_engine_line():
    with pytest.raises(ValueError):
        arm_seconds("=== 2026-12-10T06:30:44Z Qwen4 thinking off, sample\n=== 2026-12-10T06:40:00Z THINKING DONE\n")


def test_arm_seconds_refuses_an_arm_without_shutdown_line():
    with pytest.raises(ValueError):
        arm_seconds(LOG.split("(MainProcess pid=7154)")[0])


def test_compare_pairs_by_path_and_ignores_design_rows():
    off = [row("a", 1, 1), row("b", 2, 0), row("c", 3, 3)]
    on = [
        row("c", 3, 0, out_tokens=900, finish="length"),
        row("a", 1, 1, out_tokens=100, finish="stop"),
        row("b", 2, 2, out_tokens=300, finish="stop"),
        {"path": "d", "set": "design", "label": 4, "pred": 4, "out_tokens": 5, "finish": "stop"},
    ]
    r = compare(off, on, n_boot=200)
    assert r["n"] == 3
    assert r["top1_off"] == pytest.approx(66.67)
    assert r["top1_on"] == pytest.approx(66.67)
    assert r["diff"] == pytest.approx(0.0)
    assert r["right_only_on"] == 1 and r["right_only_off"] == 1
    assert r["cut_off_pct"] == pytest.approx(33.33)
    assert r["tokens_median"] == 300


def test_compare_refuses_unmatched_images():
    with pytest.raises(ValueError):
        compare([row("a", 1, 1)], [row("b", 1, 1, out_tokens=1, finish="stop")], n_boot=10)


def test_compare_interval_contains_the_difference():
    off = [row(str(i), 1, 1 if i % 2 else 0) for i in range(200)]
    on = [row(str(i), 1, 1, out_tokens=10, finish="stop") for i in range(200)]
    r = compare(off, on, n_boot=500)
    assert r["diff"] == pytest.approx(50.0)
    lo, hi = r["diff_ci"]
    assert lo < 50.0 < hi


def test_cost_per_1000_images():
    assert cost_per_1000(images_per_s=1.0, usd_per_h=3.6) == pytest.approx(1.0)
