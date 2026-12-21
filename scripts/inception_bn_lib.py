"""Inception-BN (MXNet model zoo, Inception-BN-0126): class order and evaluation preprocessing.

Preprocessing is the one MXNet documents for scoring its ImageNet models (example/image-classification, v1.x):
data/imagenet1k-val.sh packs the validation images with `im2rec.py --resize 256 --quality 90` (shorter edge to
256 with cv2.resize, JPEG re-encoded at quality 90), then score.py reads them with ImageRecordIter,
data_shape 3,224,224, rand_crop=False (center crop), mean_r/g/b 123.68,116.779,103.939 ("the inception models
needs --rgb-mean 123.68,116.779,103.939", README), no scale. ImageRecordIter hands the network RGB.
Kept Python 3.8 compatible: it runs next to MXNet 1.6.
"""

from __future__ import annotations

import re

import cv2
import numpy as np

MEAN_RGB = (123.68, 116.779, 103.939)
RESIZE = 256
CROP = 224
JPEG_QUALITY = 90
_WNID = re.compile(r"^(n\d{8})(\s|$)")


def read_synsets(text: str) -> list:
    """WordNet ids of synset.txt, in file order (= the model's output order)."""
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        m = _WNID.match(line)
        if not m:
            raise ValueError(f"not a synset line: {line!r}")
        out.append(m.group(1))
    return out


def study_index_map(model_wnids: list, study_wnids: list) -> np.ndarray:
    """m[model output index] = study label, matched by WordNet id; the two lists must hold the same classes."""
    if len(set(model_wnids)) != len(model_wnids) or set(model_wnids) != set(study_wnids):
        raise ValueError("model and study classes differ")
    pos = {w: i for i, w in enumerate(study_wnids)}
    return np.array([pos[w] for w in model_wnids], dtype=np.int64)


def short_edge_size(height: int, width: int, size: int = RESIZE) -> tuple:
    """(width, height) after im2rec.py --resize: shorter edge to `size`, integer division for the other."""
    if height > width:
        return size, height * size // width
    return width * size // height, size


def center_crop_origin(height: int, width: int, size: int = CROP) -> tuple:
    """(y, x) of ImageRecordIter's center crop (rand_crop=False)."""
    return (height - size) // 2, (width - size) // 2


def preprocess(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 image (cv2.imread) -> float32 (3, 224, 224), RGB, mean subtracted, as MXNet scores the model."""
    h, w = bgr.shape[:2]
    r = cv2.resize(bgr, short_edge_size(h, w))
    ok, buf = cv2.imencode(".jpg", r, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("JPEG encode failed")
    r = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    y, x = center_crop_origin(*r.shape[:2])
    c = r[y : y + CROP, x : x + CROP][..., ::-1].astype(np.float32) - np.array(MEAN_RGB, dtype=np.float32)
    return np.ascontiguousarray(c.transpose(2, 0, 1))
