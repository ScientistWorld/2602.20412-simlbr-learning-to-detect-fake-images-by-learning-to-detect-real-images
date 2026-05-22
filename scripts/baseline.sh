#!/bin/bash
# Run baseline comparison (MLP without LBR).
#
# The baseline trains an identical MLP but WITHOUT Latent Blending Regularization.
# This serves as the ablation comparison to prove LBR is essential.
#
# Usage:
#   bash scripts/baseline.sh [genimage|aigc]

set -e

cd "$(dirname "$0")/.."

EXPERIMENT="${1:-genimage}"

echo "=== Baseline (MLP without LBR): $EXPERIMENT ==="

if [ "$EXPERIMENT" = "genimage" ]; then
    OUTPUT_DIR="checkpoints/baseline_genimage"
    FEATURES_DIR="data/downloads/genimage/features"

    echo "Training baseline MLP (no LBR) on GenImage..."
    python3 -m baseline.train_no_lbr \
        --real_features "$FEATURES_DIR/sd14_real_features.npy" \
        --fake_features "$FEATURES_DIR/sd14_fake_features.npy" \
        --output "$OUTPUT_DIR" \
        --hidden_dim 1024 \
        --dropout 0.3 \
        --lr 1e-4 \
        --weight_decay 1e-2 \
        --batch_size 500 \
        --max_epochs 10 \
        --patience 3 \
        --device cuda

    echo "Evaluating baseline on GenImage..."
    python3 -m eval.evaluate \
        --checkpoint "simlbr_no_lbr=$OUTPUT_DIR/best_model.pt" \
        --features_dir "$FEATURES_DIR" \
        --experiment genimage \
        --hidden_dim 1024 \
        --device cuda \
        --output scoring/scores_baseline_genimage.json

elif [ "$EXPERIMENT" = "aigc" ]; then
    OUTPUT_DIR="checkpoints/baseline_aigc"
    FEATURES_DIR="data/aigc_features"

    echo "Training baseline MLP (no LBR) on AIGC..."
    python3 -m baseline.train_no_lbr \
        --real_features "$FEATURES_DIR/0_real_real_features.npy" \
        --fake_features "$FEATURES_DIR/progan_fake_features.npy" \
        --output "$OUTPUT_DIR" \
        --hidden_dim 1024 \
        --dropout 0.3 \
        --lr 1e-4 \
        --weight_decay 1e-2 \
        --batch_size 500 \
        --max_epochs 10 \
        --patience 3 \
        --device cuda

    echo "Evaluating baseline on AIGC..."
    python3 -m eval.evaluate \
        --checkpoint "$OUTPUT_DIR/best_model.pt" \
        --features_dir "$FEATURES_DIR" \
        --experiment aigc \
        --hidden_dim 1024 \
        --device cuda \
        --output scoring/scores_baseline_aigc.json
fi

echo ""
echo "=== Baseline $EXPERIMENT complete ==="
