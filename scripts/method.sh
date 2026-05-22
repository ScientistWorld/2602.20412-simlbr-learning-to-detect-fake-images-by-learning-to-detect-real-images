#!/bin/bash
# Run the SimLBR method and score its artifacts.
#
# Usage:
#   bash scripts/method.sh [genimage_core|genimage_plus|genimage_full]

set -euo pipefail

cd "$(dirname "$0")/.."

EXPERIMENT="${1:-genimage_core}"
FEATURES_DIR="${SIMLBR_FEATURES_DIR:-data/downloads/genimage/features}"
GENIMAGE_DOWNLOADS_DIR="${SIMLBR_GENIMAGE_DOWNLOADS_DIR:-data/downloads/genimage/downloads}"
GENIMAGE_EXTRACTED_DIR="${SIMLBR_GENIMAGE_EXTRACTED_DIR:-data/downloads/genimage/extracted}"
SIMLBR_DIR="checkpoints/simlbr_genimage"
BASELINE_DIR="checkpoints/baseline_genimage"
SIMLBR_DEVICE="${SIMLBR_DEVICE:-cpu}"
SIMLBR_MAX_REAL="${SIMLBR_MAX_REAL:-256}"
SIMLBR_MAX_FAKE="${SIMLBR_MAX_FAKE:-256}"
SIMLBR_EXTRACT_BATCH="${SIMLBR_EXTRACT_BATCH:-8}"
SIMLBR_TRAIN_BATCH_SET="${SIMLBR_TRAIN_BATCH+x}"
SIMLBR_MAX_EPOCHS_SET="${SIMLBR_MAX_EPOCHS+x}"
SIMLBR_BASELINE_EPOCHS_SET="${SIMLBR_BASELINE_EPOCHS+x}"
SIMLBR_TRAIN_BATCH="${SIMLBR_TRAIN_BATCH:-128}"
SIMLBR_MAX_EPOCHS="${SIMLBR_MAX_EPOCHS:-50}"
SIMLBR_BASELINE_EPOCHS="${SIMLBR_BASELINE_EPOCHS:-50}"

if [ "$EXPERIMENT" = "genimage_core" ] || [ "$EXPERIMENT" = "genimage" ]; then
    GENERATORS="${SIMLBR_GENERATORS:-sd14 biggan midjourney}"
elif [ "$EXPERIMENT" = "genimage_plus" ]; then
    GENERATORS="${SIMLBR_GENERATORS:-sd14 biggan midjourney adm}"
elif [ "$EXPERIMENT" = "genimage_full" ]; then
    GENERATORS="${SIMLBR_GENERATORS:-sd14 midjourney sd15 adm glide wukong vqdm biggan}"
    [ -n "$SIMLBR_TRAIN_BATCH_SET" ] || SIMLBR_TRAIN_BATCH=500
    [ -n "$SIMLBR_MAX_EPOCHS_SET" ] || SIMLBR_MAX_EPOCHS=10
    [ -n "$SIMLBR_BASELINE_EPOCHS_SET" ] || SIMLBR_BASELINE_EPOCHS=10
else
    echo "Unknown experiment: $EXPERIMENT"
    exit 1
fi

echo "=== Preparing GenImage core features ==="
python3 -m method.prepare_genimage_core \
    --downloads_dir "$GENIMAGE_DOWNLOADS_DIR" \
    --extracted_dir "$GENIMAGE_EXTRACTED_DIR" \
    --features_dir "$FEATURES_DIR" \
    --real_dir data/downloads/imagenet/train \
    --generators $GENERATORS \
    --max_real "$SIMLBR_MAX_REAL" \
    --max_fake "$SIMLBR_MAX_FAKE" \
    --batch_size "$SIMLBR_EXTRACT_BATCH" \
    --device "$SIMLBR_DEVICE"

echo "=== Training SimLBR with latent blending regularization ==="
python3 -m method.train \
    --real_features "$FEATURES_DIR/sd14_real_features.npy" \
    --fake_features "$FEATURES_DIR/sd14_fake_features.npy" \
    --output "$SIMLBR_DIR" \
    --hidden_dim 1024 \
    --dropout 0.3 \
    --lr 1e-4 \
    --weight_decay 1e-2 \
    --batch_size "$SIMLBR_TRAIN_BATCH" \
    --max_epochs "$SIMLBR_MAX_EPOCHS" \
    --patience 3 \
    --alpha_max 0.8 \
    --device "$SIMLBR_DEVICE"

echo "=== Training no-LBR ablation baseline ==="
python3 -m baseline.train_no_lbr \
    --real_features "$FEATURES_DIR/sd14_real_features.npy" \
    --fake_features "$FEATURES_DIR/sd14_fake_features.npy" \
    --output "$BASELINE_DIR" \
    --hidden_dim 1024 \
    --lr 1e-4 \
    --weight_decay 1e-2 \
    --batch_size "$SIMLBR_TRAIN_BATCH" \
    --max_epochs "$SIMLBR_BASELINE_EPOCHS" \
    --patience 3 \
    --device "$SIMLBR_DEVICE"

echo "=== Evaluating method artifacts ==="
SIMLBR_EVAL_DEVICE="$SIMLBR_DEVICE" \
SIMLBR_GENERATORS="$GENERATORS" \
bash scripts/evaluate.sh genimage "$FEATURES_DIR" \
    simlbr="$SIMLBR_DIR/best_model.pt" \
    simlbr_no_lbr="$BASELINE_DIR/best_model.pt"

echo "=== SimLBR method run complete ==="
