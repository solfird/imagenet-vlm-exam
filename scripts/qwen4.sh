#!/usr/bin/env bash
# Qwen4 needs vLLM >= 0.36 (nightly on 2026-12-09, per recipes.vllm.ai). Separate venv so the main run is untouched.
# Builds the venv now, waits for run.sh to finish, cancels its shutdown, scores Qwen4, then powers off.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
OUT=${EXAM_BUCKET:?set EXAM_BUCKET to an s3:// prefix you own}/results
DATA=/opt/dlami/nvme/data
export HF_HOME=/opt/dlami/nvme/hf
M=Qwen/Qwen4-35B-A3B-FP8; TAG=Qwen4-35B-A3B-FP8
stage() { echo "=== $(date -u +%FT%TZ) $*"; }

stage "qwen4 venv"
[ -d .venv-qwen4 ] || uv venv -q --python 3.12 .venv-qwen4
. .venv-qwen4/bin/activate
unset LD_LIBRARY_PATH
uv pip install -q -U --pre vllm --extra-index-url https://wheels.vllm.ai/nightly
uv pip install -q -U transformers pillow
python -c "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"

stage "qwen4 waiting for run.sh"
until grep -q "ALL DONE" run.log; do sleep 10; done
sudo shutdown -c || true
sudo shutdown -h +180 "qwen4 cap" || true      # replaces run.sh's 10-hour cap, cancelled above
( while true; do aws s3 sync results "$OUT" --only-show-errors; sleep 120; done ) &

stage "qwen4 design"
if python scripts/eval_vlm.py "$DATA" results "$M" --sets design --tag "$TAG"; then
  python - "$TAG" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(f"results/{sys.argv[1]}.jsonl") if '"design"' in l]
print(sys.argv[1], "design top-1", round(100 * sum(r["pred"] == r["label"] for r in rows) / len(rows), 1), "on", len(rows))
EOF
  stage "qwen4 full"
  python scripts/eval_vlm.py "$DATA" results "$M" --sets design,testA,testC --tag "$TAG" || stage "qwen4 FAILED on full run"
else
  stage "qwen4 FAILED on design set"
fi
aws s3 sync results "$OUT" --only-show-errors
stage "QWEN4 DONE"
sudo shutdown -h +5 "qwen4 finished"
