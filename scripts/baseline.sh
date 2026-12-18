#!/bin/bash
# Baseline: the same detector trained without latent blending (paper's "w/o LBR").
#
#   bash scripts/baseline.sh               # -> checkpoints/simlbr_no_lbr/detector.pt

set -euo pipefail
cd "$(dirname "$0")/.."
export TORCHDYNAMO_DISABLE=1 PYTHONUNBUFFERED=1
python3 -m baseline.train_no_lbr --out checkpoints/simlbr_no_lbr --seed 0
