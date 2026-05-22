#!/bin/bash
# SimLBR core-claim reproduction job.
#
# Compute nodes have no internet. Run scripts/download.sh on the login node
# before submitting this job so the DINOv3 ONNX model and GenImage archives
# are already present.

set -euo pipefail

cd /home/user

echo "=============================================="
echo "SimLBR Reproduction Job"
echo "Started: $(date)"
echo "=============================================="

export PYTHONUNBUFFERED=1
export HF_HOME="/home/user/data/downloads/hf_cache"
export HF_DATASETS_CACHE="/home/user/data/downloads/hf_cache/datasets"
export HF_HUB_CACHE="/home/user/data/downloads/hf_cache/hub"
export TRANSFORMERS_CACHE="/home/user/data/downloads/hf_cache/transformers"
export ORT_INTRA_OP_NUM_THREADS="${ORT_INTRA_OP_NUM_THREADS:-1}"
export ORT_INTER_OP_NUM_THREADS="${ORT_INTER_OP_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export SIMLBR_DEVICE="${SIMLBR_DEVICE:-cpu}"
export SIMLBR_MAX_REAL="${SIMLBR_MAX_REAL:-512}"
export SIMLBR_MAX_FAKE="${SIMLBR_MAX_FAKE:-512}"
export SIMLBR_EXTRACT_BATCH="${SIMLBR_EXTRACT_BATCH:-8}"
export SIMLBR_TRAIN_BATCH="${SIMLBR_TRAIN_BATCH:-128}"
export SIMLBR_MAX_EPOCHS="${SIMLBR_MAX_EPOCHS:-50}"
export SIMLBR_BASELINE_EPOCHS="${SIMLBR_BASELINE_EPOCHS:-50}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"

python3 - <<'PY'
import onnxruntime as ort
import torch
print("Python environment OK")
print("Torch:", torch.__version__, "CUDA:", torch.cuda.is_available())
if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
        print("ONNX Runtime CUDA DLL preload: OK")
    except Exception as exc:
        print("ONNX Runtime CUDA DLL preload failed:", exc)
print("ONNX Runtime:", ort.__version__, "providers:", ort.get_available_providers())
PY

bash scripts/method.sh genimage_core

python3 validate.py --compare

echo "Finished: $(date)"
