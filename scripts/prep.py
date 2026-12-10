"""Build the image sets and labels on the GPU instance.

Inputs: the ILSVRC2012 validation tar and its label script in S3, ReaL labels, ImageNetV2.
Outputs (under DATA): val/ (50,000 JPEGs), v2/ (10,000 JPEGs), sets.csv, real.json, classnames.json.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

BUCKET = os.environ["EXAM_IMAGENET"]  # s3:// prefix with ILSVRC2012_img_val.tar and build_validation_tree.sh
REAL_URL = "https://raw.githubusercontent.com/google-research/reassessed-imagenet/master/real.json"
V2_URL = "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz"
SEED = 20161209
DESIGN_CLASSES = 500


def sh(*cmd: str) -> None:
    subprocess.run(cmd, check=True)


def main(data: Path) -> None:
    data.mkdir(parents=True, exist_ok=True)
    raw = data / "raw"
    raw.mkdir(exist_ok=True)

    # 1. Validation images and labels from our own S3 copy.
    for name in ("ILSVRC2012_img_val.tar", "build_validation_tree.sh"):
        if not (raw / name).exists():
            sh("aws", "s3", "cp", f"{BUCKET}/{name}", str(raw / name), "--only-show-errors")
    val_dir = data / "val"
    if not val_dir.exists():
        val_dir.mkdir()
        with tarfile.open(raw / "ILSVRC2012_img_val.tar") as t:
            t.extractall(val_dir, filter="data")
    pat = re.compile(r"mv -v (ILSVRC2012_val_(\d{8})\.JPEG) (n\d{8})/")
    labels = {}
    for line in (raw / "build_validation_tree.sh").read_text().splitlines():
        m = pat.search(line)
        if m:
            labels[m.group(1)] = (int(m.group(2)), m.group(3))
    wnids = sorted({w for _, w in labels.values()})
    assert len(labels) == 50_000 and len(wnids) == 1000, (len(labels), len(wnids))
    idx = {w: i for i, w in enumerate(wnids)}  # torchvision class order = sorted WordNet ids
    per_class = {}
    for f, (_, w) in labels.items():
        per_class.setdefault(w, []).append(f)
    assert all(len(v) == 50 for v in per_class.values())

    # 2. Design set: 500 classes, one image each, fixed seed. Everything else is test A.
    rng = np.random.default_rng(SEED)
    design_classes = rng.choice(wnids, size=DESIGN_CLASSES, replace=False)
    design = {sorted(per_class[w])[rng.integers(50)] for w in design_classes}

    # 3. ImageNetV2 matched-frequency: folders are class indices 0..999.
    v2_dir = data / "v2"
    if not v2_dir.exists():
        tgz = raw / "v2.tar.gz"
        if not tgz.exists():
            urllib.request.urlretrieve(V2_URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(raw / "v2x", filter="data")
        src = next((raw / "v2x").iterdir())
        src.rename(v2_dir)

    # 4. ReaL labels (list of 50,000 label lists, in validation file order) and class names.
    if not (data / "real.json").exists():
        urllib.request.urlretrieve(REAL_URL, data / "real.json")
    from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES

    names = list(IMAGENET_CLASSNAMES)
    # open_clip's cleaned list has two collisions; use the WordNet first lemmas for one of each pair.
    assert names[657] == names[744] == "missile" and names[836] == names[837] == "sunglasses"
    names[744] = "projectile"  # n04008634 "projectile, missile"; 657 is n03773504 "missile"
    names[836] = "sunglass"  # n04355933 "sunglass" (a burning lens); 837 is n04356056 "sunglasses, dark glasses"
    assert len(names) == 1000 and len(set(names)) == 1000
    (data / "classnames.json").write_text(json.dumps(names, indent=0))

    # 5. One table for every image of every set.
    rows = []
    for f, (num, w) in sorted(labels.items()):
        rows.append({"set": "design" if f in design else "testA", "path": f"val/{f}", "val_num": num, "label": idx[w]})
    for d in sorted(v2_dir.iterdir(), key=lambda p: int(p.name)):
        for img in sorted(d.iterdir()):
            rows.append({"set": "testC", "path": f"v2/{d.name}/{img.name}", "val_num": "", "label": int(d.name)})
    with open(data / "sets.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    counts = {s: sum(r["set"] == s for r in rows) for s in ("design", "testA", "testC")}
    print(json.dumps(counts))
    assert counts == {"design": 500, "testA": 49_500, "testC": 10_000}, counts


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
