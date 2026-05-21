#!/bin/bash
# Download all data and model artifacts needed for the SimLBR core reproduction.
# Estimated total download size / disk use: ~330 GB for the selected GenImage
# archives (SD v1.4, BigGAN, Midjourney), ~500 MB for DINOv3 ONNX, and
# ~100 MB for Imagenette real-image fallback data.
# Run this on an internet-enabled node before submitting compute jobs.

set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== SimLBR downloads ==="

export HF_HOME="/home/user/data/downloads/hf_cache"
export HF_DATASETS_CACHE="/home/user/data/downloads/hf_cache/datasets"
export HF_HUB_CACHE="/home/user/data/downloads/hf_cache/hub"
export TRANSFORMERS_CACHE="/home/user/data/downloads/hf_cache/transformers"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$HF_HUB_CACHE" data/genimage/downloads

python3 - <<'PY'
import importlib.util
import subprocess
import sys
if importlib.util.find_spec("huggingface_hub") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "huggingface_hub", "tqdm"])
PY

python3 <<'PY'
import os
from pathlib import Path
import shutil
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from tqdm import tqdm

os.environ["HF_HOME"] = "/home/user/data/downloads/hf_cache"
os.environ["HF_DATASETS_CACHE"] = "/home/user/data/downloads/hf_cache/datasets"
os.environ["HF_HUB_CACHE"] = "/home/user/data/downloads/hf_cache/hub"
os.environ["TRANSFORMERS_CACHE"] = "/home/user/data/downloads/hf_cache/transformers"

snapshot_download(
    "onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX",
    cache_dir=os.environ["HF_HOME"],
)

out_dir = Path("data/genimage/downloads")
out_dir.mkdir(parents=True, exist_ok=True)

generators = {
    "stable_diffusion_v_1_4": "stable_diffusion_v_1_4_imagenet_ai_0419_sdv4",
    "BigGAN": "BigGAN_imagenet_ai_0419_biggan",
    "Midjourney": "Midjourney_imagenet_midjourney",
}

api = HfApi()
files = [s.rfilename for s in api.dataset_info("jzousz/GenImage").siblings]
for gen_key, archive_base in generators.items():
    wanted = sorted(f for f in files if f.startswith(gen_key + "/"))
    if not wanted:
        raise RuntimeError(f"No GenImage files found for {gen_key}")
    print(f"{gen_key}: {len(wanted)} files")
    for remote in tqdm(wanted, desc=gen_key):
        dest = out_dir / remote.replace("/", "_")
        if dest.exists():
            continue
        cached = hf_hub_download("jzousz/GenImage", remote, repo_type="dataset")
        shutil.copy2(cached, dest)
PY

if [ ! -d data/downloads/imagenet/train ]; then
    echo "Downloading Imagenette fallback real-image data"
    mkdir -p data/downloads
    curl -L https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz -o data/downloads/imagenette2-160.tgz
    tar -xzf data/downloads/imagenette2-160.tgz -C data/downloads
    mv data/downloads/imagenette2-160 data/downloads/imagenet
fi

echo "=== Downloads complete ==="
