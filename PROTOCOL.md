# PROTOCOL (commit before the first run; amend with dated entries, never edit)

Study: imagenet-vlm-exam, ten years after the ILSVRC 2016 challenge, the best open vision-language models (VLMs) take the ImageNet exam
Written: 2026-12-09    Reviewer of this protocol: pending (review-board, four vendors)
Output: one Solfird blog post, put through the AI Realist desk (claim ledger, desk edit, sign-off).

## 1. Claim and what would refute it

**Question.** On the ImageNet validation images, given the same 1,000 labels to choose from, do the best open VLMs of December 2026 beat the CNNs of the 2015-2016 ImageNet challenges on top-1 accuracy?

**Pre-registered expectation.** The best VLM is below the best CNN on the original labels, and the gap shrinks or reverses on the ReaL labels, because most VLM errors land on fine-grained classes (dog breeds) and on images whose original label is wrong or one of several valid ones.

**Refuted if** the best VLM beats the best CNN on the original labels with the paired 95% interval of the difference above zero, or if the gap does not shrink on ReaL (difference on ReaL minus difference on original labels, 95% interval includes zero or is negative).

Either outcome is published. The post states which one happened.

## 2. Item sets

All three test sets are used once, after the freeze tag. No image of a test set is read by a human or a model before the freeze, except as listed in "design".

| Set | Source | Size | Selection rule | Earlier runs that scored it |
|---|---|---|---|---|
| design | ILSVRC2012 validation | 500 images | `numpy.random.default_rng(20161209)`: 500 of the 1,000 classes drawn without replacement, then 1 image drawn from each | none in this series |
| test A: original labels | ILSVRC2012 validation minus the design set | 49,500 images | all remaining | none in this series |
| test B: ReaL labels | test A images that ReaL gives at least one label | counted at freeze (ReaL drops images its raters found no valid label for) | ReaL `real.json`, google-research/reassessed-imagenet, commit hash recorded | none in this series |
| test C: ImageNetV2 | ImageNetV2 matched-frequency | 10,000 images | all | none in this series |

The ILSVRC2012 archives come from our own S3 copy of the official archives (uploaded 2026-12-09, sizes checked against the original download). Labels for the validation set come from the ILSVRC2012 devkit ground truth; `build_validation_tree.sh` is checked against it (invariant 1). Every source file gets a SHA-256 in `data/MANIFEST.sha256` at the freeze.

The design set chooses the prompt wording, the image resolution setting per model, and the batch size. Nothing else.

## 3. Baselines (rows of every table, same images, same scoring code)

| Row | What | Why |
|---|---|---|
| ResNet-152 | torchvision `IMAGENET1K_V1` weights, original 2015 training recipe | ILSVRC 2015 winning architecture |
| ResNeXt-101 32x8d | torchvision `IMAGENET1K_V1` weights | ILSVRC 2016 runner-up architecture |
| Inception-v3 | torchvision `IMAGENET1K_V1` weights | 2015-2016 era, different family |
| Chance | 1 in 1,000 | no-model floor (classes are balanced, so majority class is the same) |

The `V1` weights only. The `V2` weights in torchvision use 2021 training recipes and are not 2016 models.

The 2016 challenge winner (an ensemble) has no public weights and was scored on the test set, whose labels were never released. The post quotes its published top-5 error as history, from the ILSVRC 2016 results page, and never puts it in a table with our numbers.

## 4. Metrics

| Metric | Validated by | Where | Status |
|---|---|---|---|
| Top-1 accuracy, original labels | ILSVRC standard | Russakovsky et al. 2015 | primary |
| Top-1 accuracy, ReaL labels (correct if the answer is in the image's ReaL label set) | human re-annotation | Beyer et al. 2020 | primary for the second half of the claim |
| Top-1 accuracy, ImageNetV2 | Recht et al. 2019 | ICML 2019 | descriptive |
| Top-5 | CNN rows only, as history | ILSVRC standard | descriptive; VLMs give one answer, so no VLM top-5 |

No model judge. The answer space is closed (section 5), so scoring is exact match on the class index.

## 5. Arms

Every arm sees the same images, the same 1,000 class names and the same scoring code.

| Factor | CNN arms | VLM arms |
|---|---|---|
| images | test A, C | test A, C |
| class names | n/a (index output) | the 1,000 names from the OpenAI CLIP repository's cleaned ImageNet class list (unique names; the WordNet first lemmas have duplicates such as "crane"); file hash recorded |
| answer space | argmax over 1,000 logits | constrained decoding over the same 1,000 names (vLLM structured output, `choice`), so every answer is a valid class |
| prompt | n/a | one fixed prompt chosen on the design set, image plus instruction, no file name, EXIF stripped |
| decoding | n/a | greedy, temperature 0 |
| preprocessing | torchvision transforms of each weight | each model's own processor at its default resolution |
| seeds | deterministic | deterministic; non-determinism measured (section 6) |

**VLM selection rule, fixed now:** the top four open-weight VLMs on the OpenCompass multimodal leaderboard on the freeze date that (a) have open weights under a license that allows this use, (b) run in vLLM, (c) fit one 96 GB GPU in BF16 or the vendor's own FP8 release, (d) at most one model per vendor. The list, the exact repository ids and commit hashes go into the freeze amendment. If fewer than four qualify, the study runs with what qualifies and says so.

**Compute:** one single-GPU instance in eu-central-1, Deep Learning AMI. Order of preference by rule: Spot g7e.2xlarge (RTX PRO 6000, 96 GB), then Spot g6e.2xlarge (L40S, 48 GB, which drops any model that does not fit), then on-demand g7e.2xlarge. Read the Spot placement score before bidding (COMPUTE.md). **Stop line: 40 USD total** (to be confirmed by Julien before the first paid run).

## 6. Noise and analysis, fixed now

- **Sampling uncertainty:** 95% bootstrap intervals over images (10,000 resamples, seed 20161209).
- **Paired comparison:** each VLM against the best CNN on the same images, McNemar exact test, two-sided, Holm correction over the number of VLMs. The effect size with its paired interval is the headline, the test is secondary.
- **Smallest visible difference:** computed on the design set from the share of discordant pairs; expected well under 1 point at 49,500 images. Reported in the post next to the comparison.
- **Non-determinism:** the design set is run twice per VLM. Answer agreement between the two runs is reported; under 99.5% stops the run for a look.
- **The second half of the claim** (gap shrinks on ReaL) is the difference of two paired differences, with a bootstrap interval over the same resamples.
- **ImageNetV2:** drop from test A to test C per model, reported descriptively. CNNs never trained on the validation images; VLMs may have seen them on the web. A VLM drop much smaller than the CNN drop is consistent with better generalization; a much larger drop is consistent with memorization of the validation images. Neither reading is claimed as cause.
- **Per-class breakdown** (which classes VLMs miss) is descriptive and feeds the "who is right" examples: images where the VLM answer is wrong on the original label and right on ReaL. Examples are drawn by `numpy.random.default_rng(20161209)` from that pool, not picked by hand.

## 7. Leakage audit

The training data of the VLMs is unknown, so no overlap count is possible. What the study controls:
- No file name, path or EXIF reaches a model (invariant 5).
- ImageNetV2 is the proxy for memorization (section 6), and the post says the limit next to the claim.
- The prompt and class list are identical for every image; no per-image text enters the prompt.

## 8. Number provenance

`scripts/numbers.py` reads `results/*.jsonl` and prints every number the post uses: each table cell, each interval, each count in the prose, each example's labels. Written before the post text. The claim ledger (`claims.json`) cites its output lines.

## 9. Invariants (counts that must hold, checked by `scripts/check.py`)

1. The validation labels from `build_validation_tree.sh` equal the devkit ground truth for all 50,000 images; 50 images per class.
2. Design and test A are disjoint, and together they are the 50,000 validation images.
3. Every arm scores every image of each test set: equal counts, no missing ids.
4. Every VLM answer is one of the 1,000 class names (guaranteed by constrained decoding, checked anyway).
5. No prompt contains a file name or path; images are re-encoded without EXIF.
6. CNN reproduction: each CNN top-1 on all 50,000 validation images within 0.3 points of the accuracy torchvision publishes for that weight. Outside that band, the pipeline is wrong; stop.
7. ReaL coverage: number of test A images with a ReaL label set, printed and frozen.

## 10. Pre-mortem

- **Positive (VLMs win on original labels): what else explains it?** VLMs saw the validation images during training. Check: their ImageNetV2 drop against the CNNs' drop. Also: the constrained decoding helps a VLM more than a free answer would; that is the exam we set, the post says so.
- **Negative (VLMs lose by a lot): what would a skeptic say was broken?** The prompt, the class names, or the constrained decoding hurting a model (for example a tokenizer that splits names oddly). Check: design-set accuracy per model against its published ImageNet zero-shot or classification numbers where they exist; a model far below its own published number is looked at before the test run.
- **Abstract-only reader asks first:** "Did you test the real test set?" No, its labels were never released; the post says it, with the 2016 numbers kept apart.
- **Number I will be tempted to type:** the 2016 winner's top-5 error, and the CNN accuracies from torchvision's docs. The first is a quoted source in the ledger; the second never appears, our measured numbers do.

## Amendments (date, what changed, why, what had been seen)

### 2026-12-09, lighter post
Julien: "no need for a strict protocol, this is a lighter post". This file becomes a working plan, not a frozen protocol. Dropped: review board, Holm-corrected tests, the non-determinism stop rule. Kept: the CNN reproduction check (invariant 6), one answer space for all arms, ReaL scoring, bootstrap intervals, the provenance script. Nothing had been run.

### 2026-12-10 (00:00 UTC), Inkling-2-Mini scored with its reasoning parser
- Seen at the time: Inkling-2-Mini scored 0.4% top-1 on the design set (chance 0.1%); the full run went on because nothing gated on the design score. Answers collapsed onto a few names ("tights" 16,039 of 60,000, "table lamp" 7,647, "dhole" 6,413). Gemma 4 had finished (68.2 on design); Qwen4 scored 60.0 on design and its full run was under way. No test-set number of Inkling was read.
- Cause, from the model card and the vLLM source: Inkling always opens a reasoning block ("Setting reasoning effort to its minimum does not fully disable reasoning"); the name lock applied from the first token and forced that block into class names. vLLM's recipe serves the model with `--reasoning-parser inkling`, which applies the lock only after the block closes.
- Change: Inkling is re-scored with `--reasoning-parser inkling`, `reasoning_effort` 0.0 (the minimum), `max_tokens` 1024; output tokens, finish reason and raw text are kept. The first run is kept as `Inkling-2-Mini.no-reasoning-parser.jsonl` and is not reported as a score.
- Consequence for the comparison: Inkling reasons briefly before answering; Gemma 4 and Qwen4 answer directly (thinking off). The post says so where it reports Inkling.
- New gate for every VLM: `scripts/gate.py` stops before the full run if design top-1 is under 20% or more than 5% of answers are not a class name.

### 2026-12-10 (00:25 UTC), Qwen4 context length raised to 32,768 for the remaining images
- Seen at the time: Qwen4's full run stopped at 00:22 UTC with 48,372 of 60,000 images scored. One image in the next batch rendered to a 20,106-token prompt, over `max_model_len` 16,384 (Qwen4 keeps images near native resolution; Gemma 4 resizes to a fixed size). No Qwen4 test score had been read.
- Change: the remaining images are scored with `max_model_len` 32,768, after Inkling (`scripts/qwen4_resume.sh`). The images are not resized. Scored images are unaffected: the limit only decides which prompts are accepted.

## Amendment 2026-12-10 09:00 UTC: thinking on against thinking off

**Why.** Julien, 2026-12-10, after reading that Inkling-2-Mini (which always reasons) only matches Gemma 4 on the images it
answered: "run the two vlms with thinking on". Inkling against the others compares three different models; this run
changes one factor inside each model. Seen at the time: all main results (numbers.json, commit b52fa26). Not seen: any
thinking-on output.

**Claim tested.** For Gemma 4 31B and Qwen4-35B-A3B (FP8), turning thinking on changes top-1 on the original labels by
the paired difference reported with its 95% bootstrap interval (same seed and procedure as section 6). Refuted direction
is open: the result is reported whatever its sign.

**Images.** 5,000 test A images drawn once: sorted test A paths, `numpy.random.default_rng(20161211).choice(49500, 5000,
replace=False)`, written to `data/thinking_sample.txt` before any run. Design set (500) for the gate only. No ImageNetV2.

**Arms, per model (one factor: `enable_thinking`).** Both arms on the same instance, same vLLM nightly, same prompt, same
greedy decoding, same name lock, same default image settings, `max_model_len` 32,768.
- off: `enable_thinking=False`, 32 output tokens (as in the main run). Also compared with the main run's answers on the
  same images (agreement printed; a stack change is not the effect).
- on: `enable_thinking=True` (Qwen4: maps to its default effort "high"; Gemma 4: thought channel), vLLM reasoning parser
  (`qwen4`, `qwen3` if the build lacks it; `gemma4`) so the lock applies after reasoning closes, 4,096 output tokens.
  Output that ends inside reasoning is unanswered and counts as wrong; the unanswered share is reported.
- Greedy, not the cards' thinking-mode sampling (temperature 1.0): changing decoding too would make two factors.

**Gate.** Thinking on, design set: stop that model if top-1 < 20% or more than 15% of answers are not a class name.

**Reported.** Per model: top-1 off and on with intervals, paired difference with interval, unanswered share, median and
95th percentile output tokens, wall time. Reported as is in the post if Julien keeps it.

**Cap.** One g7e.2xlarge Spot, eu-central-1, `shutdown -h +480` (8 hours, about 22 USD at the last Spot price).

**Amendment 2026-12-10 07:50 UTC (thinking run).** Gemma 4 did not start at `max_model_len` 32,768 (its KV cache needs
27.6 GB, 23.6 GB free after the weights); no Gemma 4 answer was produced. It runs again alone at 16,384, as in its main
run; prompt plus 4,096 output tokens fits. Seen at the time: Qwen4's finished arms (off 59.02, on 70.74 on the sample).

**Amendment 2026-12-10 08:15 UTC (thinking run).** Gemma 4's first thinking-on design run did not think: 500 of 500
outputs were bare names of about 5 tokens with no `<|channel>` marker, gate failed. Cause, read in vLLM's source: offline,
the structured-output reasoner is built without the request's `chat_template_kwargs`, so Gemma 4's parser assumes
thinking off and applies the name lock from the first token (Qwen4 was not affected: its prompt opens the thinking
block). Fix: `scripts/gemma4_thinking_parser.py`, Gemma 4's own parser with `enable_thinking` forced on. Same gate.

## Amendment 2026-12-21: Inception-BN added as a classifier row

**Why.** The post said the author's 2017 Raspberry Pi robot ran Inception-v3. Its code (juliensimon/johnnypi,
`part5/pi/downloadInception.sh`) fetched MXNet's model-zoo Inception-BN, `Inception-BN-0126.params`. That network is
scored here so the post can state its real number. Seen at the time: every result of the study (numbers.json,
thinking_numbers.json). Nothing else changes: same 60,000 images, same labels, same scoring code.

**Weights.** `https://apache-mxnet.s3.amazonaws.com/models/imagenet/inception-bn/Inception-BN-0126.params`,
45,284,780 bytes, sha256 `c721955eca3cd84f08fe8d76a7fc4388e9d4ef5e2cd3d07ec39f27130f3972a1`; symbol sha256
`f4bc0b1b23448b61a07520f176ce14c8a769418f2fb680498aa0010082569169`; synset.txt sha256
`acf75ef0abe89694b19056e0796401068b459c457baa30335f240c7692857355`. Same bytes in the gallery tarball
`mxnet/models/imagenet/inception-bn.tar.gz` (md5 matches its published `.md5`).

**Run.** MXNet 1.6.0 itself (x86_64 wheel under Rosetta, CPU), `scripts/eval_inception_bn.py`. Preprocessing as MXNet
documents for scoring (example/image-classification: `im2rec.py --resize 256 --quality 90`, ImageRecordIter center
crop 224, RGB, mean 123.68,116.779,103.939, no scale), `scripts/inception_bn_lib.py`.

**Gate (invariant 6, adapted).** Top-1 on all 50,000 validation images within 0.3 points of MXNet's published
0.7245 (example/image-classification/README.md, "Single Center Crop Accuracy"); torchvision publishes no number for
this weight.

**Numbers.** `scripts/inception_bn_numbers.py` runs post_numbers.main with the extra row in a scratch copy and writes
`results/inception_bn_numbers.json`; `results/numbers.json` is not rewritten. Inception-BN is flagged as a
challenge-era (2015) architecture; it does not change the best 2015-2016 CNN. Adding it moves the ImageNetV2 trend line
(fitted on all classifiers), so that line's figures exist in two versions and the post must say which it quotes.
