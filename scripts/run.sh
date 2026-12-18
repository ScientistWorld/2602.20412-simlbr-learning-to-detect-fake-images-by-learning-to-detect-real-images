#!/bin/bash
# Container smoke test for the corrected SimLBR evaluator and scripts.

set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export SIMLBR_EVAL_DEVICE="${SIMLBR_EVAL_DEVICE:-cpu}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"

echo "=============================================="
echo "SimLBR container validation"
echo "Started: $(date)"
echo "=============================================="

python3 -m py_compile \
    method/train.py \
    method/dataset.py \
    method/prepare_genimage_core.py \
    eval/evaluate.py

bash -n scripts/method.sh scripts/download.sh scripts/evaluate.sh

python3 validate.py --compare

echo "Finished: $(date)"
