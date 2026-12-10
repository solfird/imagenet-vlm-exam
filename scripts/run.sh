#!/usr/bin/env bash
# Runs on the GPU instance from ~/exam. Log: ~/exam/run.log. Results mirrored to S3 every 2 minutes.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${EXAM_BUCKET:?set EXAM_BUCKET to an s3:// prefix you own}/results
DATA=/opt/dlami/nvme/data; [ -d /opt/dlami/nvme ] || DATA=$HOME/data
export HF_HOME=${DATA%/data}/hf
VLMS=(Qwen/Qwen4-35B-A3B-FP8 google/gemma-4-31B-it thinkingmachines/Inkling-2-Mini)

sudo shutdown -h +600 "10-hour cap" || true          # hard stop: the instance terminates on shutdown
( while true; do aws s3 sync results "$OUT" --only-show-errors; sleep 120; done ) &
SYNC=$!

stage() { echo "=== $(date -u +%FT%TZ) $*"; }

stage setup
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
[ -d .venv ] || uv venv -q --python 3.12
. .venv/bin/activate
unset LD_LIBRARY_PATH   # the AMI's system cuDNN shadows the one PyTorch ships (CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED)
uv pip install -q vllm timm open_clip_torch numpy pillow
python -c "import vllm, torch, timm; print('vllm', vllm.__version__, 'torch', torch.__version__, 'timm', timm.__version__, 'gpu', torch.cuda.get_device_name())"

stage prep
python scripts/prep.py "$DATA" || { stage "prep FAILED"; exit 1; }

stage cnn
python scripts/eval_cnn.py "$DATA" results || { stage "cnn FAILED"; exit 1; }
aws s3 sync results "$OUT" --only-show-errors

for m in "${VLMS[@]}"; do
  tag=${m##*/}
  stage "vlm $m design"
  if ! python scripts/eval_vlm.py "$DATA" results "$m" --sets design --tag "$tag"; then
    stage "vlm $m FAILED on design set, skipped"; continue
  fi
  python - "$tag" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(f"results/{sys.argv[1]}.jsonl") if '"design"' in l]
print(sys.argv[1], "design top-1", round(100 * sum(r["pred"] == r["label"] for r in rows) / len(rows), 1), "on", len(rows))
EOF
  stage "vlm $m full"
  python scripts/eval_vlm.py "$DATA" results "$m" --sets design,testA,testC --tag "$tag" || stage "vlm $m FAILED on full run"
  aws s3 sync results "$OUT" --only-show-errors
  rm -rf "$HF_HOME/hub/models--${m//\//--}"            # free disk for the next model
done

kill $SYNC; aws s3 sync results "$OUT" --only-show-errors
stage "ALL DONE"
sudo shutdown -h +5 "run finished"
