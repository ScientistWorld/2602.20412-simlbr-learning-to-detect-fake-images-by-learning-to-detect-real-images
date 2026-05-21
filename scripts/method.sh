#!/bin/bash
# Run the SimLBR method and score its artifacts.
#
# Usage:
#   bash scripts/method.sh [genimage_core]

set -euo pipefail

cd /home/user

EXPERIMENT="${1:-genimage_core}"
FEATURES_DIR="data/genimage_features"
SIMLBR_DIR="checkpoints/simlbr_genimage"
BASELINE_DIR="checkpoints/baseline_genimage"

if [ "$EXPERIMENT" != "genimage_core" ] && [ "$EXPERIMENT" != "genimage" ]; then
    echo "Unknown experiment: $EXPERIMENT"
    exit 1
fi

echo "=== Preparing GenImage core features ==="
python3 -m method.prepare_genimage_core \
    --downloads_dir data/genimage/downloads \
    --extracted_dir data/genimage/extracted \
    --features_dir "$FEATURES_DIR" \
    --real_dir data/downloads/imagenet/train \
    --generators sd14 biggan midjourney \
    --max_real 6000 \
    --max_fake 6000 \
    --batch_size 64 \
    --device cuda

echo "=== Training SimLBR with latent blending regularization ==="
python3 -m method.train \
    --real_features "$FEATURES_DIR/sd14_real_features.npy" \
    --fake_features "$FEATURES_DIR/sd14_fake_features.npy" \
    --output "$SIMLBR_DIR" \
    --hidden_dim 1024 \
    --dropout 0.3 \
    --lr 1e-4 \
    --weight_decay 1e-2 \
    --batch_size 500 \
    --max_epochs 10 \
    --patience 3 \
    --alpha_max 0.8 \
    --device cuda

echo "=== Training no-LBR ablation baseline ==="
python3 -m method.train_baseline \
    --real_features "$FEATURES_DIR/sd14_real_features.npy" \
    --fake_features "$FEATURES_DIR/sd14_fake_features.npy" \
    --output "$BASELINE_DIR" \
    --hidden_dim 1024 \
    --lr 1e-4 \
    --weight_decay 1e-2 \
    --batch_size 500 \
    --max_epochs 10 \
    --patience 3 \
    --device cuda

echo "=== Evaluating method artifacts ==="
bash scripts/evaluate.sh genimage "$FEATURES_DIR" \
    simlbr="$SIMLBR_DIR/best_model.pt" \
    simlbr_no_lbr="$BASELINE_DIR/best_model.pt"

echo "=== SimLBR method run complete ==="
