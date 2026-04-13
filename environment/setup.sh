#!/bin/bash
# Install Python packages for SimLBR into /home/user/.venv
#
# Run by the system inside the container overlay.
# This script uses uv (pre-installed) to install packages into a venv.

set -e

cd /home/user

# Create venv if it doesn't exist
if [ ! -f .venv/bin/python ]; then
    echo "Creating Python venv..."
    python3 -m venv .venv
fi

export PATH="/home/user/.venv/bin:$PATH"

# Core ML packages
echo "Installing PyTorch..."
uv pip install --python .venv/bin/python --system \
    torch torchvision --index-url https://download.pytorch.org/whl/cu121

# HuggingFace ecosystem
echo "Installing transformers, datasets..."
uv pip install --python .venv/bin/python --system \
    transformers datasets huggingface_hub

# ONNX Runtime for DINOv3 feature extraction
echo "Installing ONNX Runtime GPU..."
uv pip install --python .venv/bin/python --system \
    onnxruntime-gpu

# Data processing
echo "Installing data processing packages..."
uv pip install --python .venv/bin/python --system \
    Pillow numpy scipy tqdm

echo "Setup complete!"
