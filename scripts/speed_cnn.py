"""Images per second for two classifiers on the thinking sample, same settings as eval_cnn.py.

Usage: speed_cnn.py DATA SAMPLE.txt  -> prints one JSON line per model.
Same loader as the scored run (batch 32, fp32, 8 workers, JPEG decoding included), one warm-up batch untimed.
Added 2026-12-10 (Julien: "would be interesting to compare the speed too", "and the cost per 1000 images").
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import torch
from eval_cnn import MODELS, Images
from torch.utils.data import DataLoader


@torch.inference_mode()
def main(data: Path, sample: Path) -> None:
    keep = set(sample.read_text().split("\n")) - {""}
    rows = [r for r in csv.DictReader((data / "sets.csv").read_text().splitlines()) if r["path"] in keep]
    assert len(rows) == len(keep), (len(rows), len(keep))
    for name in ("resnext101_32x8d", "eva02_large_448"):
        net, tf = MODELS[name]()
        net = net.eval().cuda()
        dl = DataLoader(Images(data, rows, tf), batch_size=32, num_workers=8)
        it = iter(dl)
        x, _ = next(it)
        net(x.cuda()).topk(5)
        torch.cuda.synchronize()
        n, t0 = 0, time.perf_counter()
        for x, _ in it:
            net(x.cuda()).topk(5).indices.cpu()
            n += len(x)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(json.dumps({"model": name, "images": n, "seconds": round(dt, 1), "images_per_s": round(n / dt, 1)}), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
