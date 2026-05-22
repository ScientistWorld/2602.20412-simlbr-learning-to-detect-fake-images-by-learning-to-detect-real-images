#!/bin/bash
# End-to-end reproduction of SimLBR paper results.
#
# This script runs the full pipeline:
# 1. Download GenImage dataset (if not already done)
# 2. Extract features using ONNX DINOv3
# 3. Train SimLBR with LBR
# 4. Evaluate and write scores.json

set -e

cd "$(dirname "$0")/.."

echo "=============================================="
echo "SimLBR End-to-End Reproduction"
echo "=============================================="

# Run the main pipeline
echo ""
echo "Running full pipeline..."
bash scripts/run.sh

echo ""
echo "=============================================="
echo "Reproduction complete"
echo "Results: scoring/scores.json"
echo "=============================================="
