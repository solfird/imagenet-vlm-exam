# License for the data and the text

© 2026 Julien Simon · CC BY 4.0 · [creativecommons.org/licenses/by/4.0](https://creativecommons.org/licenses/by/4.0/)

The result files (`results/`, `results-thinking/`), the protocol (`PROTOCOL.md`) and the text (`README.md`) are
licensed under the Creative Commons Attribution 4.0 International license. You may share and adapt them for any
purpose, commercial included, if you credit the author and link to this license.

Suggested credit: "Julien Simon, Solfird AI, imagenet-vlm-exam, CC BY 4.0."

What this license does not cover:

- The code (`scripts/`, `tests/`, `reproduce.sh`) is under the Apache License 2.0 in `LICENSE`.
- No image is in this repository. The result files name ImageNet validation images by file name and carry their
  ImageNet class index; the images themselves are under ImageNet's own terms of access (image-net.org).
- `data/classnames.json` is the list of 1,000 class names from open_clip (`zero_shot_metadata.py`, MIT license,
  from OpenAI's CLIP notebook), with two duplicate names changed (index 744 to "projectile", 836 to "sunglass").
- The ReaL labels are not copied here: `reproduce.sh` downloads them from google-research/reassessed-imagenet
  (Apache License 2.0).
- The model answers and reasoning text in the result files were produced by Gemma 4 31B (Google), Qwen4-35B-A3B
  (Qwen team, Alibaba) and Inkling-2-Mini (Thinking Machines); the models and their weights belong to their makers
  and are not in this repository.
