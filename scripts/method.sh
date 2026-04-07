#!/bin/bash
# Run SimLBR training and evaluation.
#
# This script:
# 1. Extracts DINOv3 features for training data
# 2. Trains the SimLBR model with LBR
# 3. Extracts DINOv3 features for test data
# 4. Evaluates the trained model
#
# Usage:
#   bash scripts/method.sh [genimage|aigc]

set -e

cd /home/user

EXPERIMENT="${1:-genimage}"

echo "=== SimLBR Training: $EXPERIMENT ==="

if [ "$EXPERIMENT" = "genimage" ]; then
    DATASET="genimage"
    TRAIN_GENERATOR="sd14"
    OUTPUT_DIR="checkpoints/simlbr_genimage"
    FEATURES_DIR="data/genimage_features"
    TEST_GENERATORS="midjourney sd15 adm glide wukong vqdm biggan"

    echo "GenImage experiment: train on SD v1.4, test on: $TEST_GENERATORS"

    # Check if features already exist
    if [ ! -f "$FEATURES_DIR/${TRAIN_GENERATOR}_real_features.npy" ]; then
        echo "Extracting features for GenImage training data..."
        python3 -m method.extract_all \
            --dataset genimage \
            --features_dir "$FEATURES_DIR" \
            --generators "${TRAIN_GENERATOR} real" \
            --split train
    fi

    echo "Training SimLBR on GenImage..."
    python3 -m method.train \
        --real_features "$FEATURES_DIR/real_real_features.npy" \
        --fake_features "$FEATURES_DIR/${TRAIN_GENERATOR}_fake_features.npy" \
        --output "$OUTPUT_DIR" \
        --hidden_dim 1024 \
        --dropout 0.3 \
        --lr 1e-4 \
        --weight_decay 1e-2 \
        --batch_size 500 \
        --max_epochs 10 \
        --patience 3 \
        --alpha_max 0.8 \
        --device cuda

    echo "Extracting test features..."
    python3 -m method.extract_all \
        --dataset genimage \
        --features_dir "$FEATURES_DIR" \
        --generators "real $TEST_GENERATORS" \
        --split test

    echo "Evaluating on GenImage test generators..."
    bash scripts/evaluate.sh genimage "$OUTPUT_DIR/best_model.pt" "$FEATURES_DIR"

elif [ "$EXPERIMENT" = "aigc" ]; then
    DATASET="aigc"
    TRAIN_GENERATOR="progan"
    OUTPUT_DIR="checkpoints/simlbr_aigc"
    FEATURES_DIR="data/aigc_features"
    TEST_GENERATORS="stylegan biggan cyclegan stargan gaugan stylegan2 wfir adm glide midjourney sd14 sd15 vqdm wukong dalle2"

    echo "AIGC experiment: train on ProGAN, test on: $TEST_GENERATORS"

    if [ ! -f "$FEATURES_DIR/0_real_real_features.npy" ]; then
        echo "Extracting features for AIGC training data..."
        python3 -m method.extract_all \
            --dataset aigc \
            --features_dir "$FEATURES_DIR" \
            --generators "0_real ${TRAIN_GENERATOR}" \
            --split train
    fi

    echo "Training SimLBR on AIGC..."
    python3 -m method.train \
        --real_features "$FEATURES_DIR/0_real_real_features.npy" \
        --fake_features "$FEATURES_DIR/${TRAIN_GENERATOR}_fake_features.npy" \
        --output "$OUTPUT_DIR" \
        --hidden_dim 1024 \
        --dropout 0.3 \
        --lr 1e-4 \
        --weight_decay 1e-2 \
        --batch_size 500 \
        --max_epochs 10 \
        --patience 3 \
        --alpha_max 0.8 \
        --device cuda

    echo "Extracting test features..."
    python3 -m method.extract_all \
        --dataset aigc \
        --features_dir "$FEATURES_DIR" \
        --generators "0_real $TEST_GENERATORS" \
        --split test

    echo "Evaluating on AIGC test generators..."
    bash scripts/evaluate.sh aigc "$OUTPUT_DIR/best_model.pt" "$FEATURES_DIR"

else
    echo "Unknown experiment: $EXPERIMENT"
    echo "Usage: bash scripts/method.sh [genimage|aigc]"
    exit 1
fi

echo ""
echo "=== SimLBR $EXPERIMENT complete ==="
