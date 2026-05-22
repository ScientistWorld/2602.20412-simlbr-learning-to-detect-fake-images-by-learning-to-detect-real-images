#!/bin/bash
# Download all data and model artifacts needed for the SimLBR core reproduction.
# Estimated total download size / disk use:
# - default core scope: ~330 GB for SD v1.4, BigGAN, and Midjourney archives
# - plus scope: ~366 GB after adding ADM
# - full scope: substantially larger; adds SD v1.5, GLIDE, Wukong, and VQDM
# - plus ~500 MB for DINOv3 ONNX and ~100 MB for Imagenette fallback data.
# Set SIMLBR_DOWNLOAD_SCOPE=core|plus|full to choose the GenImage archive set.
# Run this on an internet-enabled node before submitting compute jobs.

set -euo pipefail

cd "$(dirname "$0")/.."
DOWNLOAD_ROOT="$PWD/data/downloads"

echo "=== SimLBR downloads ==="

export HF_HOME="$DOWNLOAD_ROOT/hf_cache"
export HF_DATASETS_CACHE="$DOWNLOAD_ROOT/hf_cache/datasets"
export HF_HUB_CACHE="$DOWNLOAD_ROOT/hf_cache/hub"
export TRANSFORMERS_CACHE="$DOWNLOAD_ROOT/hf_cache/transformers"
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

scope = os.environ.get("SIMLBR_DOWNLOAD_SCOPE", "core").strip().lower()
generator_scopes = {
    "core": ["stable_diffusion_v_1_4", "BigGAN", "Midjourney"],
    "plus": ["stable_diffusion_v_1_4", "BigGAN", "Midjourney", "ADM"],
    "full": [
        "stable_diffusion_v_1_4",
        "stable_diffusion_v_1_5",
        "ADM",
        "glide",
        "wukong",
        "VQDM",
        "BigGAN",
        "Midjourney",
    ],
}
if scope not in generator_scopes:
    raise SystemExit(f"Unknown SIMLBR_DOWNLOAD_SCOPE={scope!r}; expected core, plus, or full")

api_url = "https://huggingface.co/api/datasets/jzousz/GenImage"
with urllib.request.urlopen(api_url) as response:
    dataset_info = json.load(response)
files = [s["rfilename"] for s in dataset_info["siblings"]]
for gen_key in generator_scopes[scope]:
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
