#!/usr/bin/env bash
# Full experiment on the lab server.
#   GPU 0: image transmission of combo 04_07_01, then the link-level curves (E1)
#   GPU 1: image transmission of combo 04_03_01
#   CPU  : EfficientNet-B4 classification (TF 2.20 has no Blackwell kernels)
# Every stage skips finished conditions, so the script can be re-run after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-configs/full.yaml}
LOG_DIR=outputs/logs
mkdir -p "$LOG_DIR"

git pull --ff-only
source .venv/bin/activate
python -m ldpc_mri sysinfo --config "$CONFIG"

( CUDA_VISIBLE_DEVICES=0 python -m ldpc_mri transmit --config "$CONFIG" --combo 04_07_01 &&
  CUDA_VISIBLE_DEVICES=0 python -m ldpc_mri link --config "$CONFIG" ) > "$LOG_DIR/gpu0.log" 2>&1 &
gpu0=$!
CUDA_VISIBLE_DEVICES=1 python -m ldpc_mri transmit --config "$CONFIG" --combo 04_03_01 \
  > "$LOG_DIR/gpu1.log" 2>&1 &
gpu1=$!
wait "$gpu0"
wait "$gpu1"

python -m ldpc_mri classify --config "$CONFIG" > "$LOG_DIR/classify.log" 2>&1
python -m ldpc_mri summarize --config "$CONFIG"
python -m ldpc_mri report --config "$CONFIG"
echo "done: $(date)"
