#!/bin/bash
# Install Python packages for SimLBR.
#
# Run by the system on the login node inside the container with a persistent overlay.
# All pip installs go here, NOT in container.def.

set -e

# Core ML packages
uv pip install --system \
    torch==2.3.0 \
    torchvision==0.18.0 \
    --index-url https://download.pytorch.org/whl/cu121

# HuggingFace ecosystem
uv pip install --system \
    transformers==4.44.0 \
    datasets==2.20.0 \
    huggingface_hub==0.24.0

# Data processing
uv pip install --system \
    Pillow==10.4.0 \
    numpy==1.26.4 \
    scipy==1.14.0

# Progress bars
uv pip install --system \
    tqdm==4.66.5

# Note: Do NOT download DINOv3 model or datasets here.
# Run scripts/download.sh in your agent turn instead (it has internet access
# and the full workspace).
# The HF model will be cached at ~/.cache/huggingface/ which is shared
# across jobs via the workspace-mounted HF cache.
