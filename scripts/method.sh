#!/bin/bash
# Reference run: train SimLBR (seed 0, paper settings) and the no-LBR baseline on the
# fixed training pool, export both as TorchScript detectors, and score them.
#
#   bash scripts/method.sh
#
# Needs data/train_pool/features.npz (committed; rebuild with
# `python3 -m data.build_train_pool extract` after scripts/download.sh).

set -euo pipefail
cd "$(dirname "$0")/.."
export TORCHDYNAMO_DISABLE=1 PYTHONUNBUFFERED=1
rm -rf checkpoints/simlbr checkpoints/simlbr_no_lbr
python3 -m method.simlbr --out checkpoints/simlbr --seed 0
bash scripts/baseline.sh
bash scripts/evaluate.sh
