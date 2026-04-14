#!/bin/bash
# SimLBR Reproduction Job - Full pipeline
#
# Handles the complete pipeline on compute nodes:
# 1. Configure Python environment (venv + CUDA libs)
# 2. Extract GenImage fake images from pre-downloaded zip files
# 3. Use ImageNet val set as real images (already available locally)
# 4. Extract DINOv3 features using ONNX Runtime with CUDA
# 5. Train SimLBR with Latent Blending Regularization
# 6. Evaluate and write scores.json
#
# Time limit: 24 hours

set -e

cd /home/user

# Remove null-byte distutils files that break Python imports
rm -f /usr/lib/python3/dist-packages/distutils-precedence.pth
rm -f /usr/local/lib/python3.12/dist-packages/distutils-precedence.pth
rm -f /usr/local/lib/python3/dist-packages/distutils-precedence.pth

echo "=============================================="
echo "SimLBR Reproduction Job"
echo "Started: $(date)"
echo "=============================================="

# Configure Python environment - use Python 3.12 at /usr/bin/python3.12
# which is outside the /home/user overlay shadow area
export PATH="/usr/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONUNBUFFERED=1
export HF_HOME="/home/user/shared/hf_cache"
export HF_DATASETS_CACHE="/home/user/shared/hf_cache/datasets"
export HF_HUB_CACHE="/home/user/shared/hf_cache/hub"
export TRANSFORMERS_CACHE="/home/user/shared/hf_cache/transformers"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH"

# Use pip cache on GPFS to avoid re-downloading
export PIP_CACHE_DIR="/home/user/shared/hf_cache/pip_cache"
mkdir -p "$PIP_CACHE_DIR"

PYTHON=/usr/bin/python3.12
echo "Python: $PYTHON"
echo "Python version: $($PYTHON --version)"

# Check if packages are already installed
if $PYTHON -c "import torch" 2>/dev/null; then
    echo "torch: already installed"
else
    echo "Installing torch and torchvision (CPU)..."
    # Use pip cache on GPFS to avoid re-downloading
    export PIP_CACHE_DIR="/home/user/shared/hf_cache/pip_cache"
    mkdir -p "$PIP_CACHE_DIR"
    # Try PyPI first (CPU-only manylinux wheel)
    $PYTHON -m pip install --break-system-packages -q --cache-dir "$PIP_CACHE_DIR" torch torchvision 2>/dev/null && echo "torch from PyPI: OK" || {
        echo "PyPI failed, trying PyTorch index..."
        $PYTHON -m pip install --break-system-packages -q --cache-dir "$PIP_CACHE_DIR" torch torchvision --index-url https://download.pytorch.org/whl/cu121
    }
fi

if $PYTHON -c "import onnxruntime" 2>/dev/null; then
    echo "onnxruntime: already installed"
else
    echo "Installing onnxruntime..."
    $PYTHON -m pip install --break-system-packages -q --cache-dir "$PIP_CACHE_DIR" onnxruntime
fi

if $PYTHON -c "import transformers" 2>/dev/null; then
    echo "transformers/datasets: already installed"
else
    echo "Installing transformers, datasets, huggingface_hub..."
    $PYTHON -m pip install --break-system-packages -q --cache-dir "$PIP_CACHE_DIR" transformers datasets huggingface_hub
fi

if $PYTHON -c "import tqdm" 2>/dev/null; then
    echo "tqdm/Pillow/numpy: already installed"
else
    echo "Installing Pillow, numpy, scipy, tqdm..."
    $PYTHON -m pip install --break-system-packages -q --cache-dir "$PIP_CACHE_DIR" Pillow numpy scipy tqdm
fi

echo "PyTorch: $($PYTHON -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $($PYTHON -c 'import torch; print(torch.cuda.is_available())')"
echo "ONNX Runtime: $($PYTHON -c 'import onnxruntime as ort; print(ort.__version__)')"
echo "ONNX providers: $($PYTHON -c 'import onnxruntime as ort; print(ort.get_available_providers())')"
export HF_HOME="/home/user/shared/hf_cache"
export HF_DATASETS_CACHE="/home/user/shared/hf_cache/datasets"
export HF_HUB_CACHE="/home/user/shared/hf_cache/hub"
export TRANSFORMERS_CACHE="/home/user/shared/hf_cache/transformers"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH"

echo "Python: $(which python)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "ONNX Runtime: $(python -c 'import onnxruntime as ort; print(ort.__version__)')"
echo "ONNX providers: $(python -c 'import onnxruntime as ort; print(ort.get_available_providers())')"

# =============================================================================
# PHASE 1: Extract GenImage fake images from zip files
# =============================================================================
echo ""
echo "=== Phase 1: Extracting GenImage fake images ==="

python3 << 'PYEOF'
import os
import sys
import zipfile
import struct
from pathlib import Path
from tqdm import tqdm

os.environ['HF_HOME'] = '/home/user/shared/hf_cache'
os.environ['HF_DATASETS_CACHE'] = '/home/user/shared/hf_cache/datasets'
os.environ['HF_HUB_CACHE'] = '/home/user/shared/hf_cache/hub'

DATA_DIR = Path('/home/user/data/genimage')
DOWNLOADS_DIR = DATA_DIR / 'downloads'
EXTRACTED_DIR = DATA_DIR / 'extracted'
DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)

# Generators to extract
GENERATORS = {
    'stable_diffusion_v_1_4': 'sd14',  # Training generator
    'BigGAN': 'biggan',                  # Test generator (GAN-based)
    'Midjourney': 'midjourney',          # Test generator
}

# Check if already extracted
def check_extracted(gen_name):
    ext_dir = EXTRACTED_DIR / gen_name
    if ext_dir.exists():
        n_files = len(list(ext_dir.glob('*.jpg'))) + len(list(ext_dir.glob('*.png')))
        if n_files > 100:
            return ext_dir, n_files
    return None, 0

# Function to merge split zip parts
def merge_split_zip(base_name, parts, output_path):
    """Merge split zip files into a single zip."""
    import io
    data = b''
    for part in tqdm(sorted(parts), desc=f'Merging {base_name}', leave=False):
        if not part.exists():
            print(f"  Missing part: {part}")
            return None
        with open(part, 'rb') as f:
            data += f.read()

    with open(output_path, 'wb') as f:
        f.write(data)
    return output_path

# Try to find pre-downloaded zip files
# We look in HF cache and local download directory
def find_and_extract():
    # Check in HF cache for downloaded zips
    hf_downloads = Path('/home/user/shared/hf_cache/datasets/downloads')
    local_downloads = DOWNLOADS_DIR

    for gen_key, gen_name in GENERATORS.items():
        ext_dir = EXTRACTED_DIR / gen_name
        ext_dir.mkdir(parents=True, exist_ok=True)

        # Check if already extracted
        existing, n = check_extracted(gen_name)
        if existing:
            print(f"  {gen_name}: Already extracted ({n} images)")
            continue

        print(f"\n  Extracting {gen_name}...")

        # Look for split zip files
        # Pattern: {gen_key}/imagenet_ai_*.z01, ..., {gen_key}/imagenet_ai_*.zip
        search_paths = [hf_downloads, local_downloads]
        base_name = f"imagenet_ai"

        # Find all potential zip files
        split_files = sorted(DOWNLOADS_DIR.glob(f'*_{gen_key.replace(" ", "_")}*.z*'))
        print(f"  Found {len(split_files)} split zip parts for {gen_key}")

        if not split_files:
            print(f"  No split zip parts found for {gen_key}, skipping")
            continue

        # Group by base name
        from collections import defaultdict
        groups = defaultdict(list)
        for f in split_files:
            # Extract base: "imagenet_ai_0419_sdv4" from "imagenet_ai_0419_sdv4.z01"
            base = f.stem.rsplit('.z', 1)[0]
            groups[base].append(f)

        for base, parts in groups.items():
            print(f"  Processing {base} ({len(parts)} parts)...")
            # Sort parts
            parts = sorted(parts, key=lambda p: p.stem)
            # Create merged zip
            merged_zip = DOWNLOADS_DIR / f'{base}.zip'
            if not merged_zip.exists():
                # Need to merge
                result = merge_split_zip(base, parts, merged_zip)
                if result is None:
                    print(f"  Failed to merge {base}")
                    continue

            # Extract
            try:
                with zipfile.ZipFile(merged_zip, 'r') as zf:
                    members = [m for m in zf.namelist() if m.endswith(('.jpg', '.png', '.jpeg', '.JPEG'))]
                    print(f"    Zip contains {len(members)} images")

                    for member in tqdm(members[:20000], desc=f'Extracting {base}', leave=False):
                        target = ext_dir / Path(member).name
                        if not target.exists():
                            zf.extract(member, EXTRACTED_DIR / '__temp__')
                            temp_path = EXTRACTED_DIR / '__temp__' / member
                            if temp_path.exists():
                                temp_path.rename(target)
            except Exception as e:
                print(f"  Error extracting {base}: {e}")

        # Count extracted
        n_files = len(list(ext_dir.glob('*.jpg'))) + len(list(ext_dir.glob('*.png')))
        print(f"  {gen_name}: Extracted {n_files} images")

        # Cleanup merged zips to save space
        for merged in DOWNLOADS_DIR.glob(f'{base}*.zip'):
            pass  # Keep for now

if __name__ == '__main__':
    find_and_extract()
    print("\nExtraction phase complete")
PYEOF

# =============================================================================
# PHASE 2: Extract DINOv3 features using ONNX model with CUDA
# =============================================================================
echo ""
echo "=== Phase 2: Extracting DINOv3 features ==="

python3 << 'PYEOF'
import os
import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm
import onnxruntime as ort

os.environ['HF_HOME'] = '/home/user/shared/hf_cache'
os.environ['HF_DATASETS_CACHE'] = '/home/user/shared/hf_cache/datasets'
os.environ['HF_HUB_CACHE'] = '/home/user/shared/hf_cache/hub'

FEATURES_DIR = Path('/home/user/data/genimage_features')
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
EXTRACTED_DIR = Path('/home/user/data/genimage/extracted')

# Load ONNX DINOv3 model
print("Loading ONNX DINOv3 model...")
model_dir = os.path.join(
    os.environ['HF_HOME'],
    'models--onnx-community--dinov3-vitb16-pretrain-lvd1689m-ONNX/snapshots',
)
snapshots = os.listdir(model_dir)
model_dir = os.path.join(model_dir, snapshots[0], 'onnx')
model_path = os.path.join(model_dir, 'model.onnx')
print(f"Model path: {model_path}")

# Try CUDA first, fallback to CPU
try:
    sess = ort.InferenceSession(model_path, providers=['CUDAExecutionProvider'])
    print("Using CUDA provider")
except Exception as e:
    print(f"CUDA failed ({e}), using CPU")
    sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])

input_name = sess.get_inputs()[0].name
output_name = sess.get_outputs()[0].name
print(f"Input: {input_name}, Output: {output_name}")

def preprocess_image(img_path, size=224):
    """Preprocess image for DINOv3."""
    try:
        from PIL import Image
        img = Image.open(img_path).convert('RGB')
        # Resize (256 for short edge, maintain aspect)
        w, h = img.size
        if w < h:
            new_w, new_h = int(size * w / h), size
        else:
            new_w, new_h = size, int(size * h / w)
        img = img.resize((new_w, new_h), Image.BICUBIC)
        # Center crop
        left = (new_w - size) // 2
        top = (new_h - size) // 2
        img = img.crop((left, top, left + size, top + size))
        # To numpy, normalize
        arr = np.array(img, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        arr = (arr - mean) / std
        arr = arr.transpose(2, 0, 1)  # HWC -> CHW
        return arr
    except Exception:
        return None

def extract_features_batch(session, input_name, output_name, image_paths, batch_size=64):
    """Extract features for a batch of images."""
    features = []
    batch_imgs = []

    for img_path in tqdm(image_paths, desc="Extracting features", leave=False):
        img = preprocess_image(img_path)
        if img is not None:
            batch_imgs.append(img)

        if len(batch_imgs) == batch_size:
            batch = np.stack(batch_imgs).astype(np.float32)
            out = session.run([output_name], {input_name: batch})[0]
            feat = out.mean(axis=1)  # Mean pool over spatial tokens
            features.append(feat)
            batch_imgs = []

    if batch_imgs:
        batch = np.stack(batch_imgs).astype(np.float32)
        out = session.run([output_name], {input_name: batch})[0]
        feat = out.mean(axis=1)
        features.append(feat)

    if features:
        return np.concatenate(features, axis=0)
    return np.array([])

def extract_for_split(data_path, label_type, name, max_images=50000):
    """Extract features for a directory of images."""
    cache_file = FEATURES_DIR / f"{name}_{label_type}_features.npy"
    if cache_file.exists():
        data = np.load(cache_file)
        print(f"  {name}/{label_type}: Already cached ({data.shape})")
        return

    dp = Path(data_path) if not isinstance(data_path, Path) else data_path
    if not dp.exists():
        print(f"  {name}/{label_type}: Directory not found: {dp}")
        return

    all_imgs = list(dp.glob('*.jpg')) + list(dp.glob('*.png')) + list(dp.glob('*.JPEG'))
    if not all_imgs:
        print(f"  {name}/{label_type}: No images found")
        return

    print(f"  {name}/{label_type}: {len(all_imgs)} images")

    # Limit
    if len(all_imgs) > max_images:
        import random
        random.seed(42)
        all_imgs = random.sample(all_imgs, max_images)
        print(f"    Limited to {max_images}")

    img_paths = [str(p) for p in all_imgs]
    feats = extract_features_batch(sess, input_name, output_name, img_paths, batch_size=64)

    if len(feats) > 0:
        np.save(cache_file, feats)
        print(f"  {name}/{label_type}: Saved {feats.shape}")

# Extract real image features (ImageNet val)
print("\nExtracting real image features...")
extract_for_split('/home/user/shared/datasets/imagenet/val', 'real', 'imagenet_val', max_images=50000)

# Extract fake image features for each generator
print("\nExtracting fake image features...")
for gen_name in ['sd14', 'biggan', 'midjourney']:
    gen_dir = EXTRACTED_DIR / gen_name
    extract_for_split(gen_dir, 'fake', gen_name, max_images=50000)

print("\nFeature extraction complete!")
for f in sorted(FEATURES_DIR.glob('*.npy')):
    size_mb = os.path.getsize(f) / 1e6
    data = np.load(f)
    print(f"  {f.name}: {data.shape} ({size_mb:.1f} MB)")
PYEOF

# =============================================================================
# PHASE 3: Train SimLBR with Latent Blending Regularization
# =============================================================================
echo ""
echo "=== Phase 3: Training SimLBR ==="

python3 << 'PYEOF'
import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

FEATURES_DIR = Path('/home/user/data/genimage_features')
CKPT_DIR = Path('/home/user/checkpoints/simlbr_genimage')
CKPT_DIR.mkdir(parents=True, exist_ok=True)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# Load features
real_file = FEATURES_DIR / 'imagenet_val_real_features.npy'
fake_file = FEATURES_DIR / 'sd14_fake_features.npy'

if not real_file.exists() or not fake_file.exists():
    print(f"ERROR: Training features not found!")
    print(f"  Real: {real_file} (exists={real_file.exists()})")
    print(f"  Fake: {fake_file} (exists={fake_file.exists()})")
    sys.exit(1)

real_feats = np.load(real_file)
fake_feats = np.load(fake_file)
print(f"Real features: {real_feats.shape}")
print(f"Fake features: {fake_feats.shape}")

# SimLBR Dataset with LBR
class SimLBRDataset:
    def __init__(self, real_feats, fake_feats, alpha_max=0.8):
        self.real = torch.from_numpy(real_feats).float()
        self.fake = torch.from_numpy(fake_feats).float()
        self.n_real = len(self.real)
        self.n_fake = len(self.fake)
        self.alpha_max = alpha_max

    def __len__(self):
        return self.n_real + self.n_fake

    def __getitem__(self, idx):
        if idx < self.n_real:
            label = random.randint(0, 1)  # 0=real, 1=fake-blended
            real_feat = self.real[idx]
            if label == 0:
                return real_feat, torch.tensor(0)
            else:
                fake_idx = random.randint(0, self.n_fake - 1)
                fake_feat = self.fake[fake_idx]
                alpha = random.random() * (self.alpha_max - 0.5) + 0.5
                blended = alpha * real_feat + (1 - alpha) * fake_feat
                return blended, torch.tensor(1)
        else:
            fake_idx = idx - self.n_real
            return self.fake[fake_idx], torch.tensor(1)

class FakeImageDetector(nn.Module):
    def __init__(self, input_dim, hidden_dim=1024, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

input_dim = real_feats.shape[1]
model = FakeImageDetector(input_dim, hidden_dim=1024, dropout=0.3)
print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")

train_dataset = SimLBRDataset(real_feats, fake_feats, alpha_max=0.8)
train_loader = DataLoader(train_dataset, batch_size=500, shuffle=True, num_workers=0)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-2)
criterion = nn.BCEWithLogitsLoss()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)

best_acc = 0.0
patience = 3
patience_counter = 0

for epoch in range(10):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for features, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/10'):
        features = features.to(device)
        labels = labels.float().to(device)

        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        preds = (torch.sigmoid(logits) > 0.5).float()
        correct += (preds == labels).sum().item()
        total += len(labels)

    acc = correct / total
    avg_loss = total_loss / total
    print(f'Epoch {epoch+1}: loss={avg_loss:.4f}, acc={acc:.4f}')

    if acc > best_acc:
        best_acc = acc
        patience_counter = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'input_dim': input_dim,
            'hidden_dim': 1024,
            'best_acc': best_acc,
        }, str(CKPT_DIR / 'best_model.pt'))
        print(f'  Saved (acc={acc:.4f})')
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f'Early stopping at epoch {epoch+1}')
            break

print(f'Training complete. Best acc: {best_acc:.4f}')
PYEOF

# =============================================================================
# PHASE 4: Evaluate on test generators
# =============================================================================
echo ""
echo "=== Phase 4: Evaluating ==="

python3 << 'PYEOF'
import os
import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

FEATURES_DIR = Path('/home/user/data/genimage_features')
CKPT_DIR = Path('/home/user/checkpoints/simlbr_genimage')
SCORING_DIR = Path('/home/user/scoring')
SCORING_DIR.mkdir(parents=True, exist_ok=True)

# Load model
ckpt = torch.load(str(CKPT_DIR / 'best_model.pt'), map_location='cpu')
model = nn.Sequential(
    nn.Linear(ckpt['input_dim'], ckpt['hidden_dim']),
    nn.ReLU(inplace=True),
    nn.Dropout(0.3),
    nn.Linear(ckpt['hidden_dim'], 1),
)
model.load_state_dict(ckpt['model_state_dict'])
model = model.cuda()
model.eval()
print(f"Model loaded (input_dim={ckpt['input_dim']})")

def evaluate(real_feats, fake_feats):
    with torch.no_grad():
        all_feats = np.concatenate([real_feats, fake_feats], axis=0)
        all_labels = np.concatenate([np.zeros(len(real_feats)), np.ones(len(fake_feats))]))
        feats_t = torch.from_numpy(all_feats).float().cuda()
        labels_t = torch.from_numpy(all_labels).long().cuda()
        logits = model(feats_t)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).long()
        acc = (preds == labels_t).float().mean().item() * 100
        real_recall = (preds[labels_t == 0] == labels_t[labels_t == 0]).float().mean().item() * 100
        fake_recall = (preds[labels_t == 1] == labels_t[labels_t == 1]).float().mean().item() * 100
    return acc, real_recall, fake_recall

# Load real features (ImageNet val)
real_feats = np.load(FEATURES_DIR / 'imagenet_val_real_features.npy')
print(f"Real features: {real_feats.shape}")

# Evaluate on all generators
generators = ['sd14', 'biggan', 'midjourney']
results = {}

for gen in generators:
    fake_path = FEATURES_DIR / f'{gen}_fake_features.npy'
    if not fake_path.exists():
        print(f"Warning: {gen} features not found")
        continue

    fake_feats = np.load(fake_path)
    acc, real_recall, fake_recall = evaluate(real_feats, fake_feats)
    results[gen] = {
        'accuracy': round(acc, 2),
        'real_recall': round(real_recall, 2),
        'fake_recall': round(fake_recall, 2),
        'n_samples': int(len(real_feats) + len(fake_feats)),
    }
    print(f"  {gen}: acc={acc:.2f}%, fake_recall={fake_recall:.2f}%, real_recall={real_recall:.2f}%")

if results:
    accuracies = [r['accuracy'] for r in results.values()]
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    wce = np.min(accuracies)
    reliability = (mean_acc - 50) / std_acc if std_acc > 0 else 0

    print(f"\nAggregate: mean_acc={mean_acc:.2f}%, std={std_acc:.2f}, wce={wce:.2f}%, rel={reliability:.2f}")

    scores = {
        'genimage_classification': {
            'generators': results,
            'mean_accuracy': round(mean_acc, 2),
            'std': round(std_acc, 2),
            'reliability': round(reliability, 2),
            'wce': round(wce, 2),
        }
    }
    with open(SCORING_DIR / 'scores.json', 'w') as f:
        json.dump(scores, f, indent=2)
    print(f"Scores written to {SCORING_DIR / 'scores.json'}")
else:
    print("ERROR: No results!")
    sys.exit(1)
PYEOF

echo ""
echo "=============================================="
echo "Job complete at $(date)"
echo "=============================================="