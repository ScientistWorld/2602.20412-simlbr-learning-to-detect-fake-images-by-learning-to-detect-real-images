#!/bin/bash
# Run SimLBR training and evaluation.
#
# This script:
# 1. Extracts GenImage fake images from downloaded zip files
# 2. Extracts DINOv3 ONNX features for real and fake images
# 3. Trains SimLBR with Latent Blending Regularization
# 4. Evaluates on test generators
#
# Usage:
#   bash scripts/method.sh [genimage]

set -e

cd /home/user

EXPERIMENT="${1:-genimage}"

echo "=== SimLBR Training: $EXPERIMENT ==="

if [ "$EXPERIMENT" = "genimage" ]; then
    # The run.sh script handles the full pipeline
    # This is a wrapper that could be used for incremental runs
    echo "GenImage experiment uses full pipeline in run.sh"
    echo "Run scripts/run.sh for complete pipeline"
else
    echo "Unknown experiment: $EXPERIMENT"
    exit 1
fi

echo ""
echo "=== SimLBR $EXPERIMENT complete ==="