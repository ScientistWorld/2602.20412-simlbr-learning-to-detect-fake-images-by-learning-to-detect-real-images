#!/bin/bash
# Download all data and models needed for SimLBR reproduction.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# Estimated total download size: ~10 GB
# - DINOv3 ONNX model: ~500 MB
# - GenImage split zips: ~9 GB (SD v1.4 + BigGAN + Midjourney)
#
# Downloads to /home/user/shared/hf_cache (blob cache) and
# /home/user/data/genimage/downloads (known location for run.sh)

set -e

cd "$(dirname "$0")/.."

echo "=== SimLBR Data Download Script ==="

export HF_HOME="/home/user/shared/hf_cache"
export HF_DATASETS_CACHE="/home/user/shared/hf_cache/datasets"
export HF_HUB_CACHE="/home/user/shared/hf_cache/hub"
export TRANSFORMERS_CACHE="/home/user/shared/hf_cache/transformers"
export HF_ASSETS_CACHE="/home/user/shared/hf_cache/assets"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$HF_HUB_CACHE"
mkdir -p "data/genimage/downloads"

# Use venv Python if available, otherwise system
if [ -f .venv/bin/python ]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="python3"
fi

echo "Using Python: $PYTHON"

# =============================================================================
# 1. Download ONNX DINOv3 model to HuggingFace cache
# =============================================================================
echo ""
echo "=== [1/3] Downloading DINOv3 ONNX model ==="

if [ -d "$HF_HOME/models--onnx-community--dinov3-vitb16-pretrain-lvd1689m-ONNX" ]; then
    echo "ONNX DINOv3 already cached"
else
    $PYTHON -c "
from huggingface_hub import snapshot_download
cache_dir = snapshot_download(
    'onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX',
    cache_dir='$HF_HOME'
)
print(f'DINOv3 ONNX cached at: {cache_dir}')
"
fi

# =============================================================================
# 2. Download GenImage dataset (selected generators as split zips)
# =============================================================================
echo ""
echo "=== [2/3] Downloading GenImage dataset (split zips) ==="

$PYTHON << 'PYEOF'
import os
from pathlib import Path
from huggingface_hub import hf_hub_download, HfApi
from tqdm import tqdm

# CRITICAL: Set HF env vars BEFORE importing huggingface_hub
# The Apptainer container may have HF_HOME pre-set to a tiny FUSE mount
os.environ['HF_HOME'] = '/home/user/shared/hf_cache'
os.environ['HF_DATASETS_CACHE'] = '/home/user/shared/hf_cache/datasets'
os.environ['HF_HUB_CACHE'] = '/home/user/shared/hf_cache/hub'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/shared/hf_cache/transformers'
os.environ['HF_ASSETS_CACHE'] = '/home/user/shared/hf_cache/assets'

# Verify the override worked
hf_cache = Path(os.environ['HF_HOME'])
print(f"HF_HOME set to: {hf_cache}")
print(f"Free space: {os.statvfs(hf_cache).f_bavail * os.statvfs(hf_cache).f_frsize / 1e12:.1f} TB")

DATA_DIR = Path('/home/user/data/genimage')
DOWNLOADS_DIR = DATA_DIR / 'downloads'
DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)

# Generators to download
GENERATORS = {
    'stable_diffusion_v_1_4': 'sd14',  # Training generator
    'BigGAN': 'biggan',                  # Test generator (GAN-based)
    'Midjourney': 'midjourney',          # Test generator
}

api = HfApi()
info = api.dataset_info('jzousz/GenImage')
all_files = list(info.siblings)

# Get files for each generator
from collections import defaultdict
gen_files = defaultdict(list)
for f in all_files:
    for gen_key in GENERATORS:
        if f.rfilename.startswith(gen_key + '/'):
            gen_files[gen_key].append(f.rfilename)

print(f"Found {len(gen_files)} generators")
for gen_key, gen_name in GENERATORS.items():
    parts = sorted(gen_files[gen_key])
    print(f"  {gen_key} ({gen_name}): {len(parts)} files")

# Download each generator's files
for gen_key, gen_name in GENERATORS.items():
    parts = sorted(gen_files[gen_key])
    if not parts:
        print(f"\n{gen_key}: No files found in dataset")
        continue

    # Check if already fully downloaded
    zip_parts = [p for p in parts if p.endswith('.zip')]
    split_parts = [p for p in parts if '.z' in p and not p.endswith('.zip')]

    print(f"\n{gen_key} ({gen_name}): {len(parts)} files ({len(zip_parts)} zips, {len(split_parts)} split parts)")

    # For split zips, download all parts
    for f in tqdm(parts, desc=f"Downloading {gen_name}"):
        # Compute destination filename (replace / with _)
        dest_name = f.replace('/', '_')
        dest_path = DOWNLOADS_DIR / dest_name

        if dest_path.exists():
            continue

        try:
            cached_path = hf_hub_download('jzousz/GenImage', f, repo_type='dataset')
            # Copy to known location
            import shutil
            shutil.copy2(cached_path, dest_path)
        except Exception as e:
            print(f"\n  Failed to download {f}: {e}")
            # Try to continue with remaining files
            continue

    # Count downloaded
    downloaded = len(list(DOWNLOADS_DIR.glob(f'{gen_key.replace(" ", "_")}*')))
    print(f"  Downloaded: {downloaded} files")

print("\nGenImage download complete")
print(f"Location: {DOWNLOADS_DIR}")
PYEOF

# =============================================================================
# 3. Verify everything
# =============================================================================
echo ""
echo "=== [3/3] Verification ==="

$PYTHON << 'PYEOF'
import os
from pathlib import Path

# Check DINOv3 ONNX
model_dir = Path(os.environ.get('HF_HOME', '/home/user/shared/hf_cache')) / 'models--onnx-community--dinov3-vitb16-pretrain-lvd1689m-ONNX/snapshots'
if model_dir.exists():
    snapshots = os.listdir(model_dir)
    onnx_path = model_dir / snapshots[0] / 'onnx' / 'model.onnx'
    if onnx_path.exists():
        size_mb = os.path.getsize(onnx_path) / 1e6
        print(f"DINOv3 ONNX: {onnx_path} ({size_mb:.1f} MB)")
    else:
        print(f"DINOv3 ONNX: NOT FOUND at {onnx_path}")
else:
    print(f"DINOv3 ONNX: Directory not found")

# Check GenImage downloads
downloads = Path('/home/user/data/genimage/downloads')
if downloads.exists():
    files = list(downloads.glob('*'))
    total_mb = sum(os.path.getsize(f) for f in files) / 1e6
    print(f"GenImage downloads: {len(files)} files ({total_mb:.1f} MB)")
    for f in sorted(files)[:3]:
        print(f"  {f.name}: {os.path.getsize(f)/1e6:.1f} MB")
    if len(files) > 3:
        print(f"  ... and {len(files)-3} more")
else:
    print(f"GenImage downloads: Directory not found")
PYEOF

echo ""
echo "=== Download complete ==="
echo "DINOv3: $HF_HOME/models--onnx-community--dinov3-vitb16-pretrain-lvd1689m-ONNX"
echo "GenImage zips: data/genimage/downloads/"
echo "Real images: /home/user/shared/datasets/imagenet/val/"