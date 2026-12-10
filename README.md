<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/solfird-ai-on-dark.svg">
  <img src="assets/solfird-ai-on-light.svg" alt="Solfird AI" width="240">
</picture>

# The ImageNet exam, ten years on: open vision-language models against the 2016 classifiers

Solfird AI · December 2026 · Julien Simon

Data, scripts and per-image answers behind the Solfird AI blog post on the same exam.
<!-- POST LINK: add the post URL here on the day it is published, not before. -->

## The result

None of the three open vision-language models (VLMs) we tested beats a 2016 classifier on ImageNet. The best,
Gemma 4 31B, gets 67.73% top-1 on 49,500 validation images, 11.57 points behind ResNeXt-101 (79.29%), the 2016
runner-up. Letting the VLM reason before it answers ("thinking") narrows the gap but does not close it: Gemma 4 rises to
71.24% and Qwen4 to 70.74%, on a 5,000-image sample, at about 8 to 20 times the cost per image.

We gave every model the same 1,000 class names and the same images, and scored the one class each model committed
to (top-1). The scope is the ImageNet 2012 validation set, the relabeled ReaL subset, and ImageNetV2 for a check
on memorized images.

## Main results

Top-1 accuracy on test A (49,500 validation images), with 95% bootstrap intervals (10,000 resamples):

| Model | Kind | Original labels | ReaL labels | ImageNetV2 |
|---|---|---:|---:|---:|
| Inception-v3 | CNN, 2015 | 77.31 [76.94, 77.68] | 83.66 | 65.58 |
| ResNet-152 | CNN, 2015 | 78.32 [77.95, 78.68] | 84.83 | 66.93 |
| ResNeXt-101 32x8d | CNN, 2016 | 79.29 [78.95, 79.64] | 85.21 | 67.50 |
| SENet-154 | CNN, 2017 | 81.31 [80.97, 81.65] | 86.36 | 70.27 |
| ConvNeXt V2 Huge | CNN, today | 88.85 [88.56, 89.12] | 90.54 | 80.92 |
| EVA-02 Large | Vision transformer, today | 90.06 [89.80, 90.33] | 91.16 | 82.66 |
| Gemma 4 31B | VLM | 67.73 [67.32, 68.14] | 74.86 | 61.14 |
| Inkling-2-Mini | VLM | 65.46 [65.05, 65.88] | 72.08 | 59.17 |
| Qwen4-35B-A3B | VLM | 59.93 [59.50, 60.35] | 66.91 | 54.70 |

Thinking on against off, on the same 5,000 test A images (paired difference, 95% bootstrap interval), with speed
and instance cost on one NVIDIA RTX PRO 6000 Blackwell (g7e.2xlarge, Spot price paid 2.8173 USD per hour):

| Model | Off | On | Difference | Cut off at 4,096 tokens | Images per second, off / on | USD per 1,000 images, off / on |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 59.02 | 70.74 | +11.72 [10.60, 12.84] | 1.26% | 25.3 / 3.21 | 0.031 / 0.24 |
| Gemma 4 31B | 67.14 | 71.24 | +4.10 [3.24, 4.98] | 3.02% | 9.98 / 0.49 | 0.078 / 1.61 |
| ResNeXt-101 (for scale) | 79.29 | | | | 1,029 | 0.0008 |
| EVA-02 Large (for scale) | 90.06 | | | | 56.1 | 0.014 |

Speed is images per second from the moment the inference engine is ready to the moment it shuts down, as the
run logs record them, with the engine batching requests as it chooses; model loading is left out. Cost is that
time at the Spot price. An answer cut off at the token limit names no class and counts as wrong. The Gemma 4
thinking-on file also holds the 500 design images used to check the setup before the run; the comparison uses
test A rows only.

Every number comes from the result files by the scripts below. ReaL scores use the 46,364 test A images that ReaL
labels. Inkling-2-Mini reasons before every answer (its card says the lowest effort does not turn reasoning
off); on 2,273 images it was still reasoning when its token budget ran out, and those count as wrong.

## Reproduce the numbers

No GPU, no model and no ImageNet images are needed: the per-image answers are in `results/`. You need [uv](https://docs.astral.sh/uv/), which fetches Python 3.12.

```sh
./reproduce.sh            # downloads ReaL's real.json, recomputes results/numbers.json
(cd scripts && uv run --no-project --python 3.12 --with 'numpy==2.*' python thinking_numbers.py)   # results-thinking/thinking_numbers.json
git diff --stat results/ results-thinking/
uv run --no-project --with numpy --with pytest pytest -q tests
```

`git diff` must print nothing. To take the measurements again you need the ImageNet 2012 validation images (from
[image-net.org](https://image-net.org), under its terms), one GPU with about 96 GB of memory, and the run scripts in
`scripts/`; `PROTOCOL.md` gives the order.

## What is in this repository

| Path | Content |
|---|---|
| [`PROTOCOL.md`](PROTOCOL.md) | The study plan as written before the runs, with dated amendments |
| [`results/`](results) | One JSON line per image and model: image path, label, the model's answer, the class it maps to; [`numbers.json`](results/numbers.json) holds every number of the post; [`Inkling-2-Mini.no-reasoning-parser.jsonl`](results/Inkling-2-Mini.no-reasoning-parser.jsonl) is the first Inkling-2-Mini run, with the list applied from the first token, kept as a record and not scored |
| [`results-thinking/`](results-thinking) | The thinking on and off runs (raw output included), the run logs, the CNN timings, [`thinking_numbers.json`](results-thinking/thinking_numbers.json) |
| [`scripts/`](scripts) | Evaluation (`eval_cnn.py`, `eval_vlm.py`, `parse.py`), run scripts (`*.sh`), the number scripts (`post_numbers.py`, `thinking_numbers.py`) |
| [`tests/`](tests) | Tests of the answer parser and of the number code |
| [`data/`](data) | The 1,000 class names used in the prompt, the list of the 5,000 thinking images |

## Where each result comes from

| Result | Evidence |
|---|---|
| Top-1, ReaL and ImageNetV2 scores, gaps to ResNeXt-101 | [`results/numbers.json`](results/numbers.json), from [`scripts/post_numbers.py`](scripts/post_numbers.py) |
| Per-image answers of each model | [`results/`](results) |
| Thinking on against off, speed, cost | [`results-thinking/thinking_numbers.json`](results-thinking/thinking_numbers.json), from [`scripts/thinking_numbers.py`](scripts/thinking_numbers.py) |
| How answers were turned into classes | [`scripts/parse.py`](scripts/parse.py), [`tests/test_parse_answer.py`](tests/test_parse_answer.py) |

## What you cannot reproduce from this repository

- **The images.** ImageNet's terms do not allow redistribution. Results name each image by its file name.
- **The ReaL labels.** `reproduce.sh` downloads them from their authors' repository.
- **The exact model outputs on other software.** A rerun of Qwen4 with thinking off on a newer vLLM build gave
  the same accuracy (59.02% against 59.26% on the same images) but a different answer on 18% of them. Scores
  reproduce; individual answers depend on the software version.

## Limits

One run per model, greedy decoding, one prompt, the 1,000 ImageNet class names as the only allowed answers. The
VLMs are open models we could run on one GPU; closed models were not tested. The thinking comparison uses 5,000 of
the 49,500 images. Speeds are for one GPU with our settings and include image reading.

## Corrections

Found an error? [Open an issue](https://github.com/solfird/imagenet-vlm-exam/issues). A correction is a new
release of this repository, and its release notes say what changed.

## Cite

```bibtex
@misc{simon2026imagenetvlm,
  author = {Simon, Julien},
  title  = {The ImageNet exam, ten years on: open vision-language models against the 2016 classifiers},
  year   = {2026},
  month  = dec,
  publisher = {Solfird AI},
  url    = {https://github.com/solfird/imagenet-vlm-exam},
}
```

GitHub's "Cite this repository" button gives the same reference from [`CITATION.cff`](CITATION.cff).

## Licenses

- The data and the results: CC BY 4.0, with the exceptions listed in [`LICENSE-DATA.md`](LICENSE-DATA.md).
- The code: Apache 2.0, in [`LICENSE`](LICENSE).
- The Solfird AI name and logo in `assets/` are not under these licenses.

Solfird AI paid for all compute; no model vendor funded or reviewed this work. Contact: julien@solfird.ai.
