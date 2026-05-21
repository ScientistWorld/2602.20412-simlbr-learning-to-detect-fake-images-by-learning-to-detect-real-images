#!/bin/bash
# Python dependencies for the SimLBR reproduction.

set -e

uv pip install --system \
    torch torchvision \
    numpy pillow tqdm scipy \
    onnxruntime-gpu nvidia-cudnn-cu12 \
    huggingface_hub
