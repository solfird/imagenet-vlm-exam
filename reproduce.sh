#!/usr/bin/env bash
# Recompute every figure of the post from the result files: writes results/numbers.json (about 40 seconds).
set -euo pipefail
cd "$(dirname "$0")"
[ -f data/real.json ] || curl -sSLf -o data/real.json \
  https://raw.githubusercontent.com/google-research/reassessed-imagenet/master/real.json
uv run --no-project --python 3.12 --with 'numpy==2.*' python scripts/post_numbers.py results data
