"""Inception-BN (MXNet model zoo, Inception-BN-0126): class order and the documented evaluation preprocessing."""

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from inception_bn_lib import (
    MEAN_RGB,
    center_crop_origin,
    preprocess,
    read_synsets,
    short_edge_size,
    study_index_map,
)

SYNSET = Path(__file__).resolve().parent / "fixtures" / "inception_bn_synset.txt"


# --- class order -------------------------------------------------------------------------------------------------


def test_fixture_is_the_model_zoo_synset_file():
    # sha256 of https://apache-mxnet.s3.amazonaws.com/models/imagenet/synset.txt, downloaded 2026-12-21
    digest = hashlib.sha256(SYNSET.read_bytes()).hexdigest()
    assert digest == "acf75ef0abe89694b19056e0796401068b459c457baa30335f240c7692857355"


def test_read_synsets_keeps_the_wordnet_id_of_each_line():
    assert read_synsets("n01440764 tench, Tinca tinca\nn01443537 goldfish, Carassius auratus\n") == [
        "n01440764", "n01443537"]


def test_read_synsets_rejects_a_line_without_a_wordnet_id():
    with pytest.raises(ValueError):
        read_synsets("tench, Tinca tinca\n")


def test_study_index_map_follows_wordnet_ids_not_positions():
    model = ["n2", "n0", "n1"]
    study = ["n0", "n1", "n2"]  # study label = position in sorted ids
    assert study_index_map(model, study).tolist() == [2, 0, 1]


def test_study_index_map_rejects_a_missing_class():
    with pytest.raises(ValueError):
        study_index_map(["n0", "n9"], ["n0", "n1"])


def test_study_index_map_rejects_a_duplicate_class():
    with pytest.raises(ValueError):
        study_index_map(["n0", "n0"], ["n0", "n1"])


def test_real_synset_file_maps_to_the_study_labels():
    # Study labels are positions in the sorted WordNet ids (prep.py, torchvision order).
    wnids = read_synsets(SYNSET.read_text())
    assert len(wnids) == 1000
    m = study_index_map(wnids, sorted(wnids))
    assert m.tolist() == list(range(1000))  # synset.txt is already in sorted order: identity
    # Spot checks against the study: label 65 is ILSVRC2012_val_00000001 (n01751748, sea snake), 0 tench, 999 toilet tissue.
    assert wnids[65] == "n01751748" and wnids[0] == "n01440764" and wnids[999] == "n15075141"


# --- preprocessing (MXNet example/image-classification: im2rec --resize 256, ImageRecordIter center crop 224) -----


def test_short_edge_size_follows_im2rec_integer_arithmetic():
    # im2rec.py: newsize = (w * 256 // h, 256) if h < w else (256, h * 256 // w); returned as (width, height)
    assert short_edge_size(height=375, width=500) == (341, 256)
    assert short_edge_size(height=500, width=333) == (256, 384)
    assert short_edge_size(height=300, width=300) == (256, 256)


def test_center_crop_origin_uses_integer_halves():
    assert center_crop_origin(height=256, width=341) == (16, 58)
    assert center_crop_origin(height=384, width=256) == (80, 16)


def test_preprocess_shape_dtype_and_mean():
    img = np.full((375, 500, 3), 128, dtype=np.uint8)  # BGR, as cv2.imread returns
    x = preprocess(img)
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    assert MEAN_RGB == (123.68, 116.779, 103.939)
    assert np.allclose(x[:, 100, 100], [128 - 123.68, 128 - 116.779, 128 - 103.939], atol=1.0)


def test_preprocess_outputs_rgb_from_bgr_input():
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[..., 2] = 200  # red in BGR order
    x = preprocess(img)
    assert x[0].mean() > 60 and x[1].mean() < -100 and x[2].mean() < -90  # channel 0 is red


def test_preprocess_crops_the_center_not_a_corner():
    img = np.zeros((256, 512, 3), dtype=np.uint8)
    img[:, 144:368] = 255  # the central 224 columns are white
    x = preprocess(img)
    assert x[0].min() > 255 - 123.68 - 20  # everything in the crop is white, JPEG ringing aside


def test_preprocess_matches_a_manual_pipeline():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8), (5, 5), 0)
    r = cv2.resize(img, (341, 256))
    r = cv2.imdecode(cv2.imencode(".jpg", r, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)
    c = r[16:240, 58:282][..., ::-1].astype(np.float32) - np.array(MEAN_RGB, dtype=np.float32)
    assert np.array_equal(preprocess(img), c.transpose(2, 0, 1))
