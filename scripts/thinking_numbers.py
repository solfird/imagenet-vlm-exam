"""Thinking on against off, on the same 5,000 test A images: accuracy, paired difference, tokens, speed, cost.

Reads results-thinking/ (per-image rows of both arms, the run logs, the CNN timing) and writes
results-thinking/thinking_numbers.json. Speed is images per second from the moment the engine is ready
(vLLM's "init engine ... took" line) to the next stage line of the run log: model loading is left out,
image reading and answer parsing are in. Cost is that time at the Spot price paid for the instance.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from numbers_lib import bootstrap

ROOT = Path(__file__).resolve().parents[1]
SEED = 20161209
USD_PER_H = 2.8173  # g7e.2xlarge Spot, eu-central-1, price paid on 2026-12-10 (PROTOCOL.md)
MODELS = ["Qwen4-35B-A3B-FP8", "gemma-4-31B-it"]

_STAGE = re.compile(r"^=== (\d{4})-(\d\d-\d\dT\d\d:\d\d:\d\d)Z (.+)$")
_ARM = re.compile(r"^(\S+) thinking (on|off), sample$")
_READY = re.compile(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[core\.py:\d+\] init engine")
_SHUTDOWN = re.compile(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[utils\.py:\d+\] \[shutdown\] Process manager: send sigterm")


def arm_seconds(log: str) -> dict[tuple[str, str], int]:
    """Seconds from engine ready to engine shutdown, for each 'MODEL thinking on|off, sample' stage of a run log.

    The shutdown line is vLLM's own, written when generation is over; it exists even when the log ends inside
    the stage, and it leaves out the scoring and file writes that follow.
    """
    out: dict[tuple[str, str], int] = {}
    current: tuple[str, str] | None = None
    ready: datetime | None = None
    year = "2026"

    def close() -> None:
        if current is not None and current not in out:
            raise ValueError(f"no engine-ready and shutdown lines for {current}")

    for line in log.splitlines():
        stage = _STAGE.match(line)
        if stage:
            close()
            year = stage.group(1)
            arm = _ARM.match(stage.group(3))
            current = (arm.group(1), arm.group(2)) if arm else None
            ready = None
            continue
        if current is None or current in out:
            continue
        m = _READY.search(line)
        if m and ready is None:
            ready = datetime.strptime(f"{year}-{m.group(1)}", "%Y-%m-%d %H:%M:%S")
            continue
        m = _SHUTDOWN.search(line)
        if m and ready is not None:
            t = datetime.strptime(f"{year}-{m.group(1)}", "%Y-%m-%d %H:%M:%S")
            out[current] = int((t - ready).total_seconds())
    close()
    return out


def _pct(x: float) -> float:
    return round(100 * float(x), 2)


def compare(off: list[dict], on: list[dict], n_boot: int = 10_000) -> dict:
    """Accuracy of both arms on the same images, the paired difference (on minus off) with a 95% interval, tokens."""
    off_by = {r["path"]: r for r in off if r["set"] == "testA"}
    on_by = {r["path"]: r for r in on if r["set"] == "testA"}
    if set(off_by) != set(on_by):
        raise ValueError(f"arms differ: {len(set(off_by) ^ set(on_by))} images in one arm only")
    paths = sorted(off_by)
    ok_off = np.array([off_by[p]["pred"] == off_by[p]["label"] for p in paths], dtype=float)
    ok_on = np.array([on_by[p]["pred"] == on_by[p]["label"] for p in paths], dtype=float)
    boot = bootstrap(np.vstack([ok_on, ok_off]), n=n_boot, seed=SEED)
    lo, hi = np.percentile(boot[:, 0] - boot[:, 1], [2.5, 97.5])
    tokens = np.array([on_by[p]["out_tokens"] for p in paths])
    cut = np.array([on_by[p]["finish"] == "length" for p in paths])
    return {
        "n": len(paths),
        "top1_off": _pct(ok_off.mean()),
        "top1_on": _pct(ok_on.mean()),
        "diff": _pct(ok_on.mean() - ok_off.mean()),
        "diff_ci": [_pct(lo), _pct(hi)],
        "right_only_on": int(((ok_on == 1) & (ok_off == 0)).sum()),
        "right_only_off": int(((ok_on == 0) & (ok_off == 1)).sum()),
        "cut_off_pct": _pct(cut.mean()),
        "tokens_median": int(np.median(tokens)),
        "tokens_p95": int(np.percentile(tokens, 95)),
    }


def cost_per_1000(images_per_s: float, usd_per_h: float = USD_PER_H) -> float:
    """Instance cost of 1,000 images at a given rate."""
    return usd_per_h * 1000 / images_per_s / 3600


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=ROOT / "results-thinking")
    a = ap.parse_args()
    secs: dict[tuple[str, str], int] = {}
    for log in sorted(a.dir.glob("thinking*.log")):
        secs.update(arm_seconds(log.read_text(errors="replace")))
    out: dict = {"usd_per_h": USD_PER_H, "models": {}, "cnn": {}}
    for m in MODELS:
        off, on = a.dir / f"{m}.off.jsonl", a.dir / f"{m}.on.jsonl"
        if not (off.exists() and on.exists()):
            continue
        r = compare(_rows(off), _rows(on))
        for arm in ("off", "on"):
            s = secs[(m, arm)]
            ips = r["n"] / s
            r[f"seconds_{arm}"] = s
            r[f"images_per_s_{arm}"] = round(ips, 2)
            r[f"usd_per_1000_{arm}"] = round(cost_per_1000(ips), 4)
        out["models"][m] = r
    for row in _rows(a.dir / "cnn_speed.jsonl"):
        ips = row["images_per_s"]
        out["cnn"][row["model"]] = {"images_per_s": round(ips, 1), "usd_per_1000": round(cost_per_1000(ips), 4)}
    (a.dir / "thinking_numbers.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
