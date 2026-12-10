#!/usr/bin/env bash
# Thinking on against thinking off, same model, same 5,000 test A images (data/thinking_sample.txt), same stack.
# Julien, 2026-12-10: "run the two vlms with thinking on". One factor changes: enable_thinking.
# Per model: thinking off on the sample (this stack), thinking on on the design set, gate, thinking on on the sample.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
OUT=${EXAM_BUCKET:?set EXAM_BUCKET to an s3:// prefix you own}/results-thinking
DATA=/opt/dlami/nvme/data; [ -d /opt/dlami/nvme ] || DATA=$HOME/data
export HF_HOME=${DATA%/data}/hf
stage() { echo "=== $(date -u +%FT%TZ) $*"; }

sudo shutdown -h +480 "8-hour cap" || { echo "no shutdown timer, stopping"; exit 1; }
mkdir -p results
( while true; do aws s3 sync results "$OUT" --only-show-errors; sleep 120; done ) &

stage setup
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d .venv ] || uv venv -q --python 3.12
. .venv/bin/activate
unset LD_LIBRARY_PATH
uv pip install -q -U --pre vllm --extra-index-url https://wheels.vllm.ai/nightly
uv pip install -q -U transformers pillow numpy open_clip_torch timm
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name())"
probe() { python -c "from vllm.reasoning import ReasoningParserManager as M; M.get_reasoning_parser('$1')" 2>/dev/null; }
QP=""; for p in qwen4 qwen3; do probe $p && { QP=$p; break; }; done
probe gemma4 || { stage "no gemma4 reasoning parser"; sudo shutdown -h +5; exit 1; }
[ -n "$QP" ] || { stage "no qwen reasoning parser"; sudo shutdown -h +5; exit 1; }
echo "reasoning parsers: $QP gemma4"
[ "$(sort -u data/thinking_sample.txt | grep -c .)" = 5000 ] || { stage "sample file is not 5,000 paths"; sudo shutdown -h +5; exit 1; }

stage prep
python scripts/prep.py "$DATA" || { stage "prep FAILED"; sudo shutdown -h +5; exit 1; }

run_model() {  # model tag parser fmt max_model_len
  local M=$1 TAG=$2 P=$3 F=$4 LEN=$5
  local COMMON=(--paths data/thinking_sample.txt --max-model-len "$LEN")
  local PLUG=(); [ "$P" = gemma4_thinking ] && PLUG=(--reasoning-parser-plugin "$PWD/scripts/gemma4_thinking_parser.py")
  stage "$TAG thinking on, smoke (8 images)"
  python scripts/eval_vlm.py "$DATA" results "$M" --sets design --limit 8 --max-model-len "$LEN" --tag "$TAG.smoke" \
    --thinking --reasoning-parser "$P" "${PLUG[@]}" --fmt "$F" --max-tokens 4096 || { stage "$TAG FAILED smoke"; FAIL=1; return; }
  python - "$TAG" <<'PY' || { stage "$TAG SMOKE FAILED: no reasoning block or no answer"; FAIL=1; return; }
import json, sys
rows = [json.loads(l) for l in open(f"results/{sys.argv[1]}.smoke.jsonl")]
for r in rows:
    print("smoke:", r["match"], r["out_tokens"], r["finish"], repr(r["raw"][:160]))
ok = sum(r["match"] == "exact" and r["out_tokens"] > 20 for r in rows)
print("smoke: thought and answered on", ok, "of", len(rows))
sys.exit(0 if ok >= 6 else 1)
PY
  stage "$TAG thinking on, design"
  python scripts/eval_vlm.py "$DATA" results "$M" --sets design --max-model-len "$LEN" --tag "$TAG.on" \
    --thinking --reasoning-parser "$P" "${PLUG[@]}" --fmt "$F" --max-tokens 4096 || { stage "$TAG FAILED thinking on design"; return; }
  python scripts/gate.py "results/$TAG.on.jsonl" --max-empty 15 || { stage "$TAG GATE FAILED"; FAIL=1; return; }
  stage "$TAG thinking off, sample"
  python scripts/eval_vlm.py "$DATA" results "$M" --sets testA "${COMMON[@]}" --tag "$TAG.off" \
    || { stage "$TAG FAILED thinking off"; return; }
  stage "$TAG thinking on, sample"
  python scripts/eval_vlm.py "$DATA" results "$M" --sets testA "${COMMON[@]}" --tag "$TAG.on" \
    --thinking --reasoning-parser "$P" "${PLUG[@]}" --fmt "$F" --max-tokens 4096 || stage "$TAG FAILED thinking on sample"
  aws s3 sync results "$OUT" --only-show-errors
  rm -rf "$HF_HOME/hub/models--${M//\//--}"
}

# max_model_len as in each model's main run: Qwen4 needs 32,768 (one image is a 20,106-token prompt); Gemma 4 runs at
# 16,384 (at 32,768 its KV cache needs 27.6 GB with 23.6 GB free; vLLM refused to start, 2026-12-10 07:10 UTC).
[ "${ONLY:-}" = gemma ] || run_model Qwen/Qwen4-35B-A3B-FP8 Qwen4-35B-A3B-FP8 "$QP" qwen4 32768
# gemma4_thinking: Gemma 4's parser with thinking forced on (scripts/gemma4_thinking_parser.py explains why).
[ "${ONLY:-}" = qwen ] || run_model google/gemma-4-31B-it gemma-4-31B-it gemma4_thinking gemma4 16384

aws s3 sync results "$OUT" --only-show-errors
stage "THINKING DONE"
if [ "${FAIL:-0}" = 1 ]; then sudo shutdown -h +20 "failed: 20 minutes to look"; else sudo shutdown -h +5 "thinking finished"; fi
