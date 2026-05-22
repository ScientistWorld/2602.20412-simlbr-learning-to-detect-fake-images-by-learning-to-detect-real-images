#!/bin/bash
# SimLBR validation job.
#
# The previous job completed feature extraction and training but failed strict
# score validation because the evaluator emitted a diagnostic-only metric. This
# job re-scores the completed checkpoints and runs the validator.

set -euo pipefail

cd /home/user

echo "=============================================="
echo "SimLBR Evaluation Validation Job"
echo "Started: $(date)"
echo "=============================================="

export PYTHONUNBUFFERED=1
export HF_HOME="/home/user/data/downloads/hf_cache"
export HF_DATASETS_CACHE="/home/user/data/downloads/hf_cache/datasets"
export HF_HUB_CACHE="/home/user/data/downloads/hf_cache/hub"
export TRANSFORMERS_CACHE="/home/user/data/downloads/hf_cache/transformers"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

python3 - <<'PY'
import torch
print("Python environment OK")
print("Torch:", torch.__version__, "CUDA:", torch.cuda.is_available())
PY

export SIMLBR_EVAL_DEVICE="${SIMLBR_EVAL_DEVICE:-cpu}"
export SIMLBR_GENERATORS="${SIMLBR_GENERATORS:-sd14 midjourney biggan}"

bash scripts/evaluate.sh \
    genimage \
    data/genimage_features \
    simlbr=checkpoints/simlbr_genimage/best_model.pt \
    simlbr_no_lbr=checkpoints/baseline_genimage/best_model.pt

python3 validate.py --compare

echo "Finished: $(date)"
