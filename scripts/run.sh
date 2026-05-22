#!/bin/bash
# ResearchGym train/test split scoring job.

set -euo pipefail

cd /home/user

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export SIMLBR_EVAL_DEVICE="${SIMLBR_EVAL_DEVICE:-cpu}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"

echo "=============================================="
echo "ResearchGym Split Evaluation"
echo "Started: $(date)"
echo "Device: ${SIMLBR_EVAL_DEVICE}"
echo "=============================================="

bash scripts/evaluate_train.sh genimage data/genimage_features
bash scripts/evaluate_test.sh genimage data/genimage_features

python3 validate.py --post-design --compare

echo "Finished: $(date)"
