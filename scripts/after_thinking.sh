#!/usr/bin/env bash
# After thinking.sh: cancel its shutdown, time the two classifiers on the same sample, upload, power off.
cd "$(dirname "$0")/.."
until grep -q "THINKING DONE" thinking.log; do sleep 10; done
sleep 5; sudo shutdown -c || true; sudo shutdown -h +30 "speed cap" || true
. .venv/bin/activate; unset LD_LIBRARY_PATH
echo "=== $(date -u +%FT%TZ) cnn speed"
python scripts/speed_cnn.py /opt/dlami/nvme/data data/thinking_sample.txt | tee results/cnn_speed.jsonl
cp thinking.log results/thinking.log
aws s3 sync results ${EXAM_BUCKET:?set EXAM_BUCKET to an s3:// prefix you own}/results-thinking --only-show-errors
echo "=== $(date -u +%FT%TZ) SPEED DONE"
sudo shutdown -h +2 "all finished"
