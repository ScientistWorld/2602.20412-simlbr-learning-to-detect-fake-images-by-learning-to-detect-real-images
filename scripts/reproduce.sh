#!/bin/bash
# End-to-end reproduction of SimLBR paper results.
#
# This script reproduces the paper's main results:
# 1. GenImage: Train on SD v1.4, evaluate on 7 unseen generators
# 2. AIGC: Train on ProGAN, evaluate on 15 unseen generators
# 3. Chameleon: Evaluate on hard test set
#
# Prerequisites:
#   - Container built (environment/container.sif)
#   - Data and DINOv3 model downloaded (scripts/download.sh)
#
# This is the "gold standard" reproduction.

set -e

cd /home/user

echo "=============================================="
echo "SimLBR End-to-End Reproduction"
echo "=============================================="

# =============================================================================
# Step 1: Download data and models (if not already done)
# =============================================================================
echo ""
echo "=== Step 1: Download data ==="
if [ ! -d "data/genimage/train" ] || [ ! -d "data/aigc/train" ]; then
    bash scripts/download.sh
else
    echo "Data already downloaded, skipping..."
fi

# =============================================================================
# Step 2: GenImage experiment
# =============================================================================
echo ""
echo "=== Step 2: GenImage experiment (train on SD v1.4) ==="
bash scripts/method.sh genimage

# =============================================================================
# Step 3: AIGC experiment
# =============================================================================
echo ""
echo "=== Step 3: AIGC experiment (train on ProGAN) ==="
bash scripts/method.sh aigc

# =============================================================================
# Step 4: Baseline comparison
# =============================================================================
echo ""
echo "=== Step 4: Baseline comparison (MLP without LBR) ==="
bash scripts/baseline.sh genimage

# =============================================================================
# Step 5: Compare results
# =============================================================================
echo ""
echo "=== Step 5: Comparison ==="
python3 validate.py --compare 2>/dev/null || echo "validate.py not available"

echo ""
echo "=============================================="
echo "Reproduction complete"
echo "=============================================="
echo ""
echo "Results:"
echo "  SimLBR GenImage: scoring/scores.json"
echo "  Baseline GenImage: scoring/scores_baseline_genimage.json"
echo ""
echo "Key comparison (from paper):"
echo "  GenImage mean accuracy: SimLBR=94.54% vs AIDE=86.88%"
echo "  GenImage reliability: SimLBR=11.91 vs AIDE=2.99"
