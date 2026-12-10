"""Score the 2015-2017 challenge-era CNNs on every image of sets.csv.

torchvision IMAGENET1K_V1 weights (original recipes) and timm's legacy SENet-154 (ILSVRC 2017 winner's architecture).
Writes results/<model>.jsonl: one line per image with the top-5 class indices.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models


def tv(ctor, weights):
    return lambda: (ctor(weights=weights), weights.transforms())


def tm(name):
    def load():
        net = timm.create_model(name, pretrained=True)
        cfg = timm.data.resolve_data_config({}, model=net)
        return net, timm.data.create_transform(**cfg)

    return load


MODELS = {
    "resnet152": tv(models.resnet152, models.ResNet152_Weights.IMAGENET1K_V1),
    "resnext101_32x8d": tv(models.resnext101_32x8d, models.ResNeXt101_32X8D_Weights.IMAGENET1K_V1),
    "inception_v3": tv(models.inception_v3, models.Inception_V3_Weights.IMAGENET1K_V1),
    "senet154": tm("legacy_senet154.in1k"),
    # Today's counterparts: best CNN and best classifier of any kind in timm's ImageNet results.
    "convnextv2_huge_512": tm("convnextv2_huge.fcmae_ft_in22k_in1k_512"),
    "eva02_large_448": tm("eva02_large_patch14_448.mim_m38m_ft_in22k_in1k"),
}

# timm results-imagenet.csv top-1 (fetched 2026-12-09): our run must land within 0.3 points.
REFERENCE_TOP1 = {
    "resnet152": 78.330, "resnext101_32x8d": 79.308, "inception_v3": 77.472, "senet154": 81.320,
    "convnextv2_huge_512": 88.860, "eva02_large_448": 90.056,
}


class Images(Dataset):
    def __init__(self, data: Path, rows: list[dict], tf) -> None:
        self.data, self.rows, self.tf = data, rows, tf

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        return self.tf(Image.open(self.data / r["path"]).convert("RGB")), i


@torch.inference_mode()
def main(data: Path, out: Path) -> None:
    rows = list(csv.DictReader((data / "sets.csv").read_text().splitlines()))
    out.mkdir(parents=True, exist_ok=True)
    for name, load in MODELS.items():
        dest = out / f"{name}.jsonl"
        if dest.exists():
            continue
        net, tf = load()
        net = net.eval().cuda()
        dl = DataLoader(Images(data, rows, tf), batch_size=32, num_workers=8)
        lines = []
        for x, ids in dl:
            top5 = net(x.cuda()).topk(5).indices.cpu().tolist()
            for i, t in zip(ids.tolist(), top5):
                r = rows[i]
                lines.append(json.dumps({"path": r["path"], "set": r["set"], "label": int(r["label"]), "top5": t}))
        dest.write_text("\n".join(lines) + "\n")
        val = [json.loads(l) for l in lines if '"testC"' not in l]
        assert len(val) == 50_000, len(val)
        top1 = 100 * sum(r["top5"][0] == r["label"] for r in val) / 50_000
        gap = top1 - REFERENCE_TOP1[name]
        print(f"{name} val top-1 {top1:.3f} (timm {REFERENCE_TOP1[name]:.3f}, gap {gap:+.3f})", flush=True)
        if abs(gap) > 0.3:
            dest.rename(dest.with_suffix(".FAILED.jsonl"))
            sys.exit(f"pipeline check failed for {name}: gap {gap:+.3f} > 0.3 points")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
