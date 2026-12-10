#!/usr/bin/env bash
# Re-score Inkling-2-Mini with its reasoning parser, after Qwen4.
# First run (2026-12-09) scored 0.4 on the design set: Inkling always opens a reasoning block
# (card: minimum effort "does not fully disable reasoning"), and the name lock forced that block
# into class names ("tights", "table lamp"). With --reasoning-parser inkling, vLLM applies the lock
# only after the block closes (recipes.vllm.ai serves the model with --reasoning-parser inkling).
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
OUT=${EXAM_BUCKET:?set EXAM_BUCKET to an s3:// prefix you own}/results
DATA=/opt/dlami/nvme/data
export HF_HOME=/opt/dlami/nvme/hf
M=thinkingmachines/Inkling-2-Mini; TAG=Inkling-2-Mini
ARGS=(--reasoning-parser inkling --reasoning-effort 0.0 --max-tokens 1024 --tag "$TAG")
stage() { echo "=== $(date -u +%FT%TZ) $*"; }
finish() { aws s3 sync results "$OUT" --only-show-errors; stage "$1"; sudo shutdown -h +5 "inkling finished"; exit 0; }

stage "inkling waiting for qwen4"
until grep -q "QWEN4 DONE" qwen4.log; do sleep 10; done
sleep 20                                   # qwen4.sh sets its own +5 shutdown right after the line
sudo shutdown -c || true
sudo shutdown -h +300 "inkling cap" || true
. .venv/bin/activate
unset LD_LIBRARY_PATH
( while true; do aws s3 sync results "$OUT" --only-show-errors; sleep 120; done ) &

[ -f results/$TAG.jsonl ] && mv results/$TAG.jsonl results/$TAG.no-reasoning-parser.jsonl
stage "inkling design"
python scripts/eval_vlm.py "$DATA" results "$M" --sets design "${ARGS[@]}" || finish "INKLING FAILED on design set"
python scripts/gate.py results/$TAG.jsonl || finish "INKLING GATE FAILED"
stage "inkling full"
python scripts/eval_vlm.py "$DATA" results "$M" --sets design,testA,testC "${ARGS[@]}" || finish "INKLING FAILED on full run"
finish "INKLING DONE"
