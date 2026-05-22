#!/bin/bash
# Run baseline comparison (MLP without LBR).
#
# The baseline trains an identical MLP but WITHOUT Latent Blending Regularization.
# This serves as the ablation comparison to prove LBR is essential.
#
# Usage:
#   bash scripts/baseline.sh [genimage]

set -e

cd "$(dirname "$0")/.."

EXPERIMENT="${1:-genimage}"

echo "=== Baseline (MLP without LBR): $EXPERIMENT ==="

if [ "$EXPERIMENT" != "genimage" ]; then
    echo "Unsupported baseline experiment: $EXPERIMENT"
    echo "The packaged baseline currently covers the active genimage_classification gym target."
    exit 1
fi

OUTPUT_DIR="checkpoints/baseline_genimage"
FEATURES_DIR="${SIMLBR_FEATURES_DIR:-data/downloads/genimage/features}"
SIMLBR_DEVICE="${SIMLBR_DEVICE:-cuda}"
SIMLBR_TRAIN_BATCH="${SIMLBR_TRAIN_BATCH:-500}"
SIMLBR_BASELINE_EPOCHS="${SIMLBR_BASELINE_EPOCHS:-10}"

echo "Training baseline MLP (no LBR) on GenImage..."
python3 -m baseline.train_no_lbr \
    --real_features "$FEATURES_DIR/sd14_real_features.npy" \
    --fake_features "$FEATURES_DIR/sd14_fake_features.npy" \
    --output "$OUTPUT_DIR" \
    --hidden_dim 1024 \
    --dropout 0.3 \
    --lr 1e-4 \
    --weight_decay 1e-2 \
    --batch_size "$SIMLBR_TRAIN_BATCH" \
    --max_epochs "$SIMLBR_BASELINE_EPOCHS" \
    --patience 3 \
    --device "$SIMLBR_DEVICE"

echo "Evaluating baseline on GenImage..."
SIMLBR_EVAL_DEVICE="$SIMLBR_DEVICE" \
bash scripts/evaluate.sh genimage "$FEATURES_DIR" \
    simlbr_no_lbr="$OUTPUT_DIR/best_model.pt"

echo ""
echo "=== Baseline $EXPERIMENT complete ==="
