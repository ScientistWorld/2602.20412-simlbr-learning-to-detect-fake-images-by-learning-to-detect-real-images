#!/bin/bash
# Evaluate trained models against the paper's metrics.
#
# This script evaluates SimLBR and baseline models on the GenImage and AIGC
# benchmarks, computing accuracy, recall, reliability, and worst-case estimates.
#
# OUTPUT CONTRACT: Writes scoring/scores.json
#
# Usage:
#   bash scripts/evaluate.sh <experiment> <checkpoint_path> <features_dir>
#
# Examples:
#   bash scripts/evaluate.sh genimage checkpoints/simlbr_genimage data/genimage_features
#   bash scripts/evaluate.sh aigc checkpoints/simlbr_aigc data/aigc_features

set -e

cd /home/user

EXPERIMENT="${1:-genimage}"
CHECKPOINT="${2:-checkpoints/simlbr_genimage/best_model.pt}"
FEATURES_DIR="${3:-data/genimage_features}"

mkdir -p scoring

echo "=== Evaluating SimLBR on $EXPERIMENT ==="
echo "Checkpoint: $CHECKPOINT"
echo "Features: $FEATURES_DIR"

python3 -m eval.evaluate \
    --checkpoint "$CHECKPOINT" \
    --features_dir "$FEATURES_DIR" \
    --experiment "$EXPERIMENT" \
    --hidden_dim 1024 \
    --device cuda \
    --output scoring/scores.json

echo ""
echo "=== Evaluation complete ==="
echo "Results written to scoring/scores.json"
