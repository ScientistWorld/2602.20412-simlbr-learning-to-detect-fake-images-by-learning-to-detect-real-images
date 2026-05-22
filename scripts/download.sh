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
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$HF_HUB_CACHE" \
    data/downloads/genimage/downloads \
    data/downloads/dinov3-vitb16-pretrain-lvd1689m-ONNX/onnx

python3 <<'PY'
import os
import json
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

os.environ["HF_HOME"] = "/home/user/data/downloads/hf_cache"
os.environ["HF_DATASETS_CACHE"] = "/home/user/data/downloads/hf_cache/datasets"
os.environ["HF_HUB_CACHE"] = "/home/user/data/downloads/hf_cache/hub"
os.environ["TRANSFORMERS_CACHE"] = "/home/user/data/downloads/hf_cache/transformers"

def download(url: str, dest: Path):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)
    tmp.replace(dest)

model_base = "https://huggingface.co/onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX/resolve/main/onnx"
model_dir = Path("data/downloads/dinov3-vitb16-pretrain-lvd1689m-ONNX/onnx")
download(f"{model_base}/model.onnx", model_dir / "model.onnx")
download(f"{model_base}/model.onnx_data", model_dir / "model.onnx_data")

out_dir = Path("data/downloads/genimage/downloads")
out_dir.mkdir(parents=True, exist_ok=True)

generators = {
    "stable_diffusion_v_1_4": "stable_diffusion_v_1_4_imagenet_ai_0419_sdv4",
    "BigGAN": "BigGAN_imagenet_ai_0419_biggan",
    "Midjourney": "Midjourney_imagenet_midjourney",
}

api_url = "https://huggingface.co/api/datasets/jzousz/GenImage"
with urllib.request.urlopen(api_url) as response:
    dataset_info = json.load(response)
files = [s["rfilename"] for s in dataset_info["siblings"]]
for gen_key, archive_base in generators.items():
    wanted = sorted(f for f in files if f.startswith(gen_key + "/"))
    if not wanted:
        raise RuntimeError(f"No GenImage files found for {gen_key}")
    print(f"{gen_key}: {len(wanted)} files")
    for idx, remote in enumerate(wanted, start=1):
        dest = out_dir / remote.replace("/", "_")
        if dest.exists():
            continue
        quoted = urllib.parse.quote(remote)
        url = f"https://huggingface.co/datasets/jzousz/GenImage/resolve/main/{quoted}"
        print(f"[{gen_key} {idx}/{len(wanted)}] {remote}")
        download(url, dest)
PY

if [ ! -d data/downloads/imagenet/train ]; then
    echo "Downloading Imagenette fallback real-image data"
    mkdir -p data/downloads
    curl -L https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz -o data/downloads/imagenette2-160.tgz
    tar -xzf data/downloads/imagenette2-160.tgz -C data/downloads
    mv data/downloads/imagenette2-160 data/downloads/imagenet
fi

echo "=== Downloads complete ==="
