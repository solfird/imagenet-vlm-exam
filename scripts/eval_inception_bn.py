"""Score MXNet's model-zoo Inception-BN (Inception-BN-0126, the 2017 robot's network) on every image of sets.csv.

Same output as eval_cnn.py: results/inception_bn.jsonl, one line per image, keys path, set, label, top5 (study label
ids). Run in MXNet itself (1.6.0, the last macOS wheel, x86_64 under Rosetta), CPU, no translation of the graph.
Preprocessing: inception_bn_lib.preprocess (MXNet's documented scoring pipeline). Pipeline check as eval_cnn.py:
top-1 on all 50,000 validation images within 0.3 points of the published number, else the file is renamed .FAILED.

Usage: eval_inception_bn.py DATA_DIR OUT_DIR MODEL_PREFIX SYNSET_TXT
(MODEL_PREFIX: path prefix of Inception-BN-symbol.json and Inception-BN-0126.params)
Environment: uv run --no-project --python cpython-3.8-macos-x86_64 --with mxnet==1.6.0 --with "numpy<1.20"
             --with opencv-python-headless==4.8.1.78 python scripts/eval_inception_bn.py ...
"""

from __future__ import annotations

import csv
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import cv2
import mxnet as mx
import numpy as np

from inception_bn_lib import preprocess, read_synsets, study_index_map

EPOCH = 126
BATCH = 64
SHARDS = 10
# MXNet example/image-classification/README.md, "Single Center Crop Accuracy": imagenet1k-inception-bn 0.7245 0.9079
REFERENCE_TOP1, REFERENCE_TOP5 = 72.45, 90.79


def _score(job: tuple) -> list:
    """Score rows[start:stop] in one process (this MXNet wheel computes on one core, so shards run side by side)."""
    data, prefix, rows, to_study = job
    cv2.setNumThreads(1)
    sym, arg, aux = mx.model.load_checkpoint(prefix, EPOCH)
    mod = mx.mod.Module(symbol=sym, context=mx.cpu(), label_names=["softmax_label"])
    mod.bind(for_training=False, data_shapes=[("data", (BATCH, 3, 224, 224))],
             label_shapes=[("softmax_label", (BATCH,))])
    mod.set_params(arg, aux)
    lines = []
    for s in range(0, len(rows), BATCH):
        chunk = rows[s : s + BATCH]
        x = np.zeros((BATCH, 3, 224, 224), dtype=np.float32)  # a short last batch is padded with zeros, then dropped
        for j, r in enumerate(chunk):
            img = cv2.imread(str(Path(data) / r["path"]), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"unreadable image {r['path']}")
            x[j] = preprocess(img)
        mod.forward(mx.io.DataBatch([mx.nd.array(x)]), is_train=False)
        prob = mod.get_outputs()[0].asnumpy()[: len(chunk)]
        top5 = np.argsort(-prob, axis=1, kind="stable")[:, :5]
        for r, t in zip(chunk, top5):
            lines.append(json.dumps({"path": r["path"], "set": r["set"], "label": int(r["label"]),
                                     "top5": [int(to_study[k]) for k in t]}))
    return lines


def main(data: Path, out: Path, prefix: str, synset: Path, shards: int = SHARDS) -> None:
    rows = list(csv.DictReader((data / "sets.csv").read_text().splitlines()))
    dest = out / "inception_bn.jsonl"
    if dest.exists():
        sys.exit(f"{dest} exists")
    wnids = read_synsets(synset.read_text())
    to_study = study_index_map(wnids, sorted(wnids)).tolist()  # study labels: positions in sorted WordNet ids
    step = -(-len(rows) // shards)
    jobs = [(str(data), prefix, rows[i : i + step], to_study) for i in range(0, len(rows), step)]
    with get_context("spawn").Pool(len(jobs)) as pool:
        lines = [line for part in pool.map(_score, jobs) for line in part]  # map keeps the order of the rows
    assert [json.loads(l)["path"] for l in lines] == [r["path"] for r in rows]
    out.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n")
    val = [json.loads(l) for l in lines if '"testC"' not in l]
    assert len(val) == 50_000, len(val)
    top1 = 100 * sum(r["top5"][0] == r["label"] for r in val) / 50_000
    top5 = 100 * sum(r["label"] in r["top5"] for r in val) / 50_000
    gap = top1 - REFERENCE_TOP1
    print(f"inception_bn val top-1 {top1:.3f} (MXNet {REFERENCE_TOP1:.3f}, gap {gap:+.3f}); "
          f"top-5 {top5:.3f} (MXNet {REFERENCE_TOP5:.3f}, gap {top5 - REFERENCE_TOP5:+.3f})", flush=True)
    if abs(gap) > 0.3:
        dest.rename(dest.with_suffix(".FAILED.jsonl"))
        sys.exit(f"pipeline check failed for inception_bn: gap {gap:+.3f} > 0.3 points")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), *map(int, sys.argv[5:6]))
