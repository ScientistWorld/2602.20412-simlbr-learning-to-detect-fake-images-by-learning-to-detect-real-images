#!/bin/bash
# Download all data and models needed for SimLBR reproduction.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# Estimated total download size: ~20 GB
# Estimated disk usage after extraction: ~30 GB
#
# Downloads:
#   - DINOv3 model (facebook/dinov3-base): ~300 MB
#   - GenImage dataset from HuggingFace: ~15 GB
#   - AIGC dataset from HuggingFace: ~5 GB

set -e

cd "$(dirname "$0")/.."

echo "=== SimLBR Data Download Script ==="

# Create directories
mkdir -p data/genimage
mkdir -p data/aigc
mkdir -p checkpoints
mkdir -p shared_hf_cache

# =============================================================================
# 1. Download DINOv3 model to HuggingFace cache
# =============================================================================
echo ""
echo "=== [1/3] Downloading DINOv3 model ==="
if [ -d "/home/user/shared/hf_cache/facebook/dinov3-base" ]; then
    echo "DINOv3 already cached at /home/user/shared/hf_cache/facebook/dinov3-base"
else
    echo "Downloading DINOv3-base..."
    python3 -c "
from transformers import AutoImageProcessor, AutoModel
processor = AutoImageProcessor.from_pretrained('facebook/dinov3-base')
model = AutoModel.from_pretrained('facebook/dinov3-base')
print('DINOv3 downloaded successfully')
"
    echo "DINOv3 downloaded to HuggingFace cache"
fi

# =============================================================================
# 2. Download GenImage dataset
# =============================================================================
echo ""
echo "=== [2/3] Downloading GenImage dataset ==="
if [ -d "data/genimage/train" ]; then
    echo "GenImage already downloaded"
else
    echo "Downloading GenImage dataset from HuggingFace..."
    python3 -c "
from datasets import load_dataset
import os

# Load GenImage dataset
ds = load_dataset('GenImage/GenImage', split='train')
print(f'GenImage train: {len(ds)} samples')

# Save images to disk for faster loading
for i, item in enumerate(ds):
    img = item['image']
    label = item['label']
    gen = item.get('source', 'unknown')
    # Create directory structure: data/genimage/train/<label>/
    label_dir = f'data/genimage/train/{label}'
    os.makedirs(label_dir, exist_ok=True)
    ext = img.format or 'jpg'
    img.save(f'{label_dir}/{i:06d}.{ext}')
    if (i + 1) % 1000 == 0:
        print(f'  Saved {i+1}/{len(ds)} images...')
print(f'GenImage train saved: {len(ds)} images')
"
    echo "GenImage train split downloaded"
fi

# =============================================================================
# 3. Download AIGC dataset
# =============================================================================
echo ""
echo "=== [3/3] Downloading AIGC dataset ==="
if [ -d "data/aigc/train" ]; then
    echo "AIGC already downloaded"
else
    echo "Downloading AIGC dataset from HuggingFace..."
    python3 -c "
from datasets import load_dataset
import os

ds = load_dataset('AIGCDetect23/AIGCDetect23', split='train')
print(f'AIGC train: {len(ds)} samples')

for i, item in enumerate(ds):
    img = item['image']
    label = item['label']
    gen = item.get('source', str(label))
    label_dir = f'data/aigc/train/{label}_{gen}'
    os.makedirs(label_dir, exist_ok=True)
    ext = img.format or 'jpg'
    img.save(f'{label_dir}/{i:06d}.{ext}')
    if (i + 1) % 1000 == 0:
        print(f'  Saved {i+1}/{len(ds)} images...')
print(f'AIGC train saved: {len(ds)} images')
"
    echo "AIGC train split downloaded"
fi

echo ""
echo "=== Download complete ==="
echo "DINOv3 model: HuggingFace cache"
echo "GenImage: data/genimage/"
echo "AIGC: data/aigc/"
