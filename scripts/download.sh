#!/bin/bash
# Fetch everything the gym needs from public sources. Run on a node with internet.
# Every step is idempotent: files that already exist with the right size are skipped.
#
# Disk use: ~0.35 GB DINOv3 ONNX weights + ~4.7 GB training-pool images
# (+ ~1.1 GB dev images only if eval/train/data/features_*.npz are missing).
#
# Sources:
#   DINOv3 ViT-B/16 (ONNX export)  huggingface.co/onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX
#   GenImage                         huggingface.co/datasets/jzousz/GenImage
# The training-pool images are single members of GenImage's SD v1.4 split archive,
# read with HTTP range requests (no 95 GB archive download). Set
# SIMLBR_SD14_LOCAL_DIR=/path/to/folder to read them from a local copy of the
# archive volumes instead (files named stable_diffusion_v_1_4_imagenet_ai_0419_sdv4.zNN/.zip).

set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== SimLBR gym downloads ==="

# 1. Frozen DINOv3 ViT-B/16 feature extractor (ONNX, CPU inference).
python3 - <<'PY'
import shutil, time, urllib.request
from pathlib import Path

base = "https://huggingface.co/onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX/resolve/main/onnx"
out = Path("data/downloads/dinov3-vitb16-pretrain-lvd1689m-ONNX/onnx")
out.mkdir(parents=True, exist_ok=True)
for name in ("model.onnx", "model.onnx_data"):
    dest = out / name
    if dest.exists() and dest.stat().st_size > 0:
        print(f"ok   {dest}")
        continue
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(6):
        try:
            print(f"get  {base}/{name}")
            with urllib.request.urlopen(f"{base}/{name}", timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            tmp.replace(dest)
            break
        except Exception as exc:
            if attempt == 5:
                raise
            print(f"retry after {exc!r}")
            time.sleep(2 ** attempt * 5)
PY

# 2. Training-pool images (8192 SD v1.4 fakes + 8192 ImageNet-train reals; the
#    member list is data/train_pool/manifest.json) -> data/downloads/train_pool_raw/.
if [ -n "${SIMLBR_SD14_LOCAL_DIR:-}" ]; then
    python3 -m data.build_train_pool fetch --local_dir "$SIMLBR_SD14_LOCAL_DIR"
else
    python3 -m data.build_train_pool fetch --threads 8
fi

# 3. Dev-set images, only needed to rebuild eval/train/data/features_*.npz
#    (those feature files are committed, so this normally does nothing).
if [ ! -f eval/train/data/features_clean.npz ] || [ ! -f eval/train/data/features_jpeg75.npz ]; then
    python3 eval/train/build_dev_set.py fetch --threads 8
fi
# The hidden evaluation set (when present) is rebuilt the same way by its own builder.
if [ -f eval/test/build_test_set.py ] && \
   { [ ! -f eval/test/data/features_clean.npz ] || [ ! -f eval/test/data/features_jpeg75.npz ]; }; then
    python3 eval/test/build_test_set.py fetch --threads 8
fi

echo "=== Downloads complete ==="
