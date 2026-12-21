"""Inception-BN's numbers, from the repo's own scoring code, without rewriting results/numbers.json.

Usage: inception_bn_numbers.py RESULTS_DIR DATA_DIR THINKING_DIR
Writes RESULTS_DIR/inception_bn_numbers.json:
- "all": post_numbers.main with Inception-BN added to the classifier rows (era flag True: a 2015 architecture,
  Ioffe and Szegedy). Every other model's entry is checked equal to RESULTS_DIR/numbers.json; differing keys are listed.
- "against_vlms": post_numbers.main again with Inception-BN as the only challenge-era classifier, so its headline
  pairs are each VLM minus Inception-BN, same resamples; flipped here to Inception-BN minus each VLM.
- "thinking": thinking_numbers.compare on the 5,000 sample images, Inception-BN against each VLM's thinking-on
  (and thinking-off) arm, flipped to Inception-BN minus the VLM.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import post_numbers
from thinking_numbers import compare

STEM = "inception_bn"
ROW = ("Inception-BN", 2015, True)


def neg(v):
    if isinstance(v, list):
        return [round(-v[1], 2), round(-v[0], 2)]
    return round(-v, 2)


def flip(r: dict) -> dict:
    """compare(off=classifier, on=vlm) gives on minus off; return classifier minus VLM."""
    renamed = {"right_only_on": "right_only_vlm", "right_only_off": "right_only_classifier"}
    out = {renamed.get(k, k): v for k, v in r.items() if k not in ("top1_off", "top1_on", "diff", "diff_ci")}
    out.update({"top1_classifier": r["top1_off"], "top1_vlm": r["top1_on"], "diff": neg(r["diff"]),
                "diff_ci": neg(r["diff_ci"])})
    return out


def on_sample(rows: list, sample: set) -> list:
    """Classifier rows of the thinking sample, in the shape compare() reads (answer under 'pred')."""
    return [{"path": r["path"], "set": r["set"], "label": r["label"], "pred": r["top5"][0]}
            for r in rows if r["set"] == "testA" and r["path"] in sample]


def with_cnns(base: dict, stem: str, row: tuple, only_era: bool = False) -> dict:
    out = {k: (v[0], v[1], False) if only_era else v for k, v in base.items()}
    out[stem] = row
    return out


def _rows(p: Path) -> list:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def _run(results: Path, data: Path, cnns: dict) -> dict:
    saved = post_numbers.CNNS
    post_numbers.CNNS = cnns
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for s in list(cnns) + list(post_numbers.VLMS):
                (Path(tmp) / f"{s}.jsonl").symlink_to((results / f"{s}.jsonl").resolve())
            return post_numbers.main(Path(tmp), data)
    finally:
        post_numbers.CNNS = saved


def main(results: Path, data: Path, thinking: Path) -> dict:
    base = dict(post_numbers.CNNS)
    published = json.loads((results / "numbers.json").read_text())
    a = _run(results, data, with_cnns(base, STEM, ROW))
    changed = sorted(k for k in published if k != "models" and published[k] != a[k])
    changed += sorted(f"models.{m}" for m in published["models"] if published["models"][m] != a["models"][m])
    b = _run(results, data, with_cnns(base, STEM, ROW, only_era=True))
    assert b["headline"]["best_cnn_2015_2016"] == STEM
    against = {v: {k: neg(x) for k, x in d.items()} for v, d in b["headline"]["pairs"].items()}

    sample = set(data.joinpath("thinking_sample.txt").read_text().split())
    ibn = on_sample(_rows(results / f"{STEM}.jsonl"), sample)
    assert len(ibn) == 5000, len(ibn)
    think = {}
    for m in ("gemma-4-31B-it", "Qwen4-35B-A3B-FP8"):
        for arm in ("on", "off"):
            vlm = _rows(thinking / f"{m}.{arm}.jsonl")
            if arm == "off":  # off arm rows have no token fields in every file; compare reads them from 'on'
                vlm = [{**r, "out_tokens": r.get("out_tokens", 0), "finish": r.get("finish", "stop")} for r in vlm]
            r = flip(compare(ibn, vlm))
            if arm == "off":
                r = {k: v for k, v in r.items() if k not in ("tokens_median", "tokens_p95", "cut_off_pct")}
            think[f"{m}.{arm}"] = r

    out = {"model": a["models"][STEM], "n": a["n"], "changed_vs_numbers_json": changed,
           "v2_trend_with_inception_bn": a["v2_trend"], "headline_unchanged": a["headline"] == published["headline"],
           "against_vlms_testA": against, "thinking_sample": think}
    (results / "inception_bn_numbers.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])), indent=1))
