#!/usr/bin/env bash
# Finish Qwen4 after Inkling. The full run stopped at 00:22 UTC on 2026-12-10, 48,372 of 60,000 scored:
# one image became a 20,106-token prompt (Qwen4 keeps images near native resolution), over max_model_len 16,384.
# Resume with 32,768. Images already scored are unaffected: the limit only decides which prompts are accepted.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
OUT=${EXAM_BUCKET:?set EXAM_BUCKET to an s3:// prefix you own}/results
DATA=/opt/dlami/nvme/data
export HF_HOME=/opt/dlami/nvme/hf
stage() { echo "=== $(date -u +%FT%TZ) $*"; }

stage "qwen4 resume waiting for inkling"
until grep -q -E "INKLING (DONE|FAILED|GATE FAILED)" inkling.log; do sleep 10; done
sleep 20                                   # inkling.sh sets its own +5 shutdown right after the line
sudo shutdown -c || true
sudo shutdown -h +120 "qwen4 resume cap" || true
. .venv-qwen4/bin/activate
unset LD_LIBRARY_PATH
( while true; do aws s3 sync results "$OUT" --only-show-errors; sleep 120; done ) &
stage "qwen4 resume"
python scripts/eval_vlm.py "$DATA" results Qwen/Qwen4-35B-A3B-FP8 --sets design,testA,testC \
  --tag Qwen4-35B-A3B-FP8 --max-model-len 32768 || stage "qwen4 resume FAILED"
aws s3 sync results "$OUT" --only-show-errors
stage "QWEN4 RESUME DONE"
sudo shutdown -h +5 "all finished"
