"""Small functions numbers.py builds on, kept apart so they are tested."""

from __future__ import annotations

import re

import numpy as np

_VAL = re.compile(r"ILSVRC2012_val_(\d{8})\.JPEG$")


def answer_of(row: dict) -> int:
    """Class the model committed to: first of a CNN's top 5, or a VLM's single answer (-1 if none)."""
    return row["top5"][0] if "top5" in row else row["pred"]


def val_index(path: str) -> int:
    """0-based position in real.json of a validation image (file numbers start at 1)."""
    m = _VAL.search(path)
    if not m:
        raise ValueError(path)
    return int(m.group(1)) - 1


def real_correct(answer: int, labels: list[int]) -> bool | None:
    """ReaL scoring: right if the answer is in the image's label set; None if the set is empty."""
    if not labels:
        return None
    return answer in labels


def bootstrap(x: np.ndarray, n: int = 10_000, seed: int = 20161209, chunk: int = 200) -> np.ndarray:
    """Means of each row of x (models x images, 0/1 or any value) over n resamples of the images.

    Resampling with replacement is drawn as multinomial counts per image, the same images for every
    row of x, so paired differences between rows come out of the same resamples. Returns (n, rows).
    """
    rng = np.random.default_rng(seed)
    m = x.shape[1]
    out = np.empty((n, x.shape[0]))
    p = np.full(m, 1.0 / m)
    for s in range(0, n, chunk):
        k = min(chunk, n - s)
        w = rng.multinomial(m, p, size=k).astype(np.float64)
        out[s : s + k] = w @ x.T / m
    return out
