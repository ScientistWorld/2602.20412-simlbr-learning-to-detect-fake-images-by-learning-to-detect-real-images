#!/bin/bash
# SimLBR Reproduction Job - Full pipeline
#
# Handles the complete pipeline on compute nodes:
# 1. Configure HuggingFace cache
# 2. Download datasets and DINOv3 model
# 3. Extract DINOv3 features for all generators
# 4. Train SimLBR with LBR on GenImage
# 5. Evaluate and write scores.json
#
# Time budget: ~24 hours max. The pipeline is designed to be resumable.

set -e

cd /home/user

echo "=============================================="
echo "SimLBR Reproduction Job"
echo "Started: $(date)"
echo "=============================================="

# =============================================================================
# Configure HuggingFace cache
# =============================================================================
export HF_HOME="/home/user/shared/hf_cache"
export HF_DATASETS_CACHE="/home/user/shared/hf_cache/datasets"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"
echo "HF_HOME=$HF_HOME"

# =============================================================================
# PHASE 1: Load DINOv3 and download GenImage dataset
# =============================================================================
echo ""
echo "=== Phase 1: Loading DINOv3 and downloading GenImage ==="

python3 << 'PYEOF'
import os, sys
os.environ['HF_HOME'] = '/home/user/shared/hf_cache'
os.environ['HF_DATASETS_CACHE'] = '/home/user/shared/hf_cache/datasets'
sys.path.insert(0, '.')

# Load DINOv3 (will be cached after first download)
print("[1] Loading DINOv3...")
from transformers import AutoImageProcessor, AutoModel
processor = AutoImageProcessor.from_pretrained('facebook/dinov3-base')
model = AutoModel.from_pretrained('facebook/dinov3-base')
print("DINOv3 ready")
PYEOF

# =============================================================================
# PHASE 2: Download GenImage and extract DINOv3 features
# =============================================================================
echo ""
echo "=== Phase 2: Downloading GenImage and extracting features ==="

python3 << 'PYEOF'
import os, sys, torch, json
os.environ['HF_HOME'] = '/home/user/shared/hf_cache'
os.environ['HF_DATASETS_CACHE'] = '/home/user/shared/hf_cache/datasets'
sys.path.insert(0, '.')

import numpy as np
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModel

device = 'cuda'
print("Loading DINOv3...")
model = AutoModel.from_pretrained('facebook/dinov3-base').to(device)
model.eval()
processor = AutoImageProcessor.from_pretrained('facebook/dinov3-base')
print("DINOv3 ready")

from torchvision import transforms
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

os.makedirs('data/genimage_features', exist_ok=True)

def extract_features_for_subset(images, cache_name):
    """Extract features for a batch of PIL images."""
    cache_path = f'data/genimage_features/{cache_name}_features.npy'
    if os.path.exists(cache_path):
        print(f'  Skipping {cache_name} (cached)')
        return

    all_features = []
    batch_imgs = []

    for img in tqdm(images, desc=cache_name, leave=False):
        try:
            img_rgb = img.convert('RGB')
            img_t = transform(img_rgb)
            batch_imgs.append(img_t)
        except Exception:
            continue

        if len(batch_imgs) == 64:
            batch = torch.stack(batch_imgs).to(device)
            with torch.no_grad():
                inputs = processor(images=batch, return_tensors='pt')
                inputs = {k: v.to(device) for k, v in inputs.items()}
                outputs = model(**inputs)
                feat = outputs.last_hidden_state.mean(dim=1).float().cpu().numpy()
            all_features.append(feat)
            batch_imgs = []

    if batch_imgs:
        batch = torch.stack(batch_imgs).to(device)
        with torch.no_grad():
            inputs = processor(images=batch, return_tensors='pt')
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            feat = outputs.last_hidden_state.mean(dim=1).float().cpu().numpy()
        all_features.append(feat)

    if all_features:
        features = np.concatenate(all_features, axis=0)
        np.save(cache_path, features)
        print(f'  {cache_name}: {features.shape} ({len(features)} images)')
    else:
        print(f'  {cache_name}: no features extracted')

# Download GenImage dataset
print("\n[2] Downloading GenImage dataset...")
ds = load_dataset('GenImage/GenImage', split='train')
print(f'GenImage train size: {len(ds)}')

# Group images by source and label
from collections import defaultdict
groups = defaultdict(list)
for i, item in enumerate(ds):
    src = item.get('source', 'unknown')
    lbl = item['label']  # 0=real, 1=fake
    groups[(src, lbl)].append(item['image'])
    if (i + 1) % 50000 == 0:
        print(f'  Loaded {i+1}/{len(ds)}')

print(f'\nGroups found: {len(groups)}')
for (src, lbl), imgs in sorted(groups.items()):
    cache_name = f"{src}_real" if lbl == 0 else f"{src}_fake"
    print(f'  {src} (label={lbl}): {len(imgs)} images')

# Extract features for each group
for (source, label), images in sorted(groups.items()):
    cache_name = f"{source}_real" if label == 0 else f"{source}_fake"
    extract_features_for_subset(images, cache_name)

print('\nFeature extraction complete')

# Save dataset metadata
metadata = {
    'generators': sorted(set(k[0] for k in groups.keys())),
    'total_images': len(ds),
}
with open('data/genimage_features/metadata.json', 'w') as f:
    json.dump(metadata, f)
PYEOF

# =============================================================================
# PHASE 3: Train SimLBR
# =============================================================================
echo ""
echo "=== Phase 3: Training SimLBR on GenImage ==="

python3 << 'PYEOF'
import os, sys, json, random
sys.path.insert(0, '.')
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# Load metadata to find the training generator
features_dir = 'data/genimage_features'
metadata_path = f'{features_dir}/metadata.json'
if not os.path.exists(metadata_path):
    print("ERROR: metadata.json not found")
    sys.exit(1)

with open(metadata_path) as f:
    metadata = json.load(f)
generators = metadata['generators']
print(f"Available generators: {generators}")

# Find training generator (sd14 or sd1.4 or the first one)
train_gen = None
for g in generators:
    g_lower = g.lower()
    if 'sd14' in g_lower or 'sd1.4' in g_lower or 'sd_1.4' in g_lower:
        train_gen = g
        break
if train_gen is None and generators:
    train_gen = generators[0]
    print(f"Note: sd14 not found, using first generator: {train_gen}")

real_path = f'{features_dir}/{train_gen}_real_features.npy'
fake_path = f'{features_dir}/{train_gen}_fake_features.npy'
if not os.path.exists(real_path) or not os.path.exists(fake_path):
    print(f"ERROR: Training features not found!")
    print(f"  Expected: {real_path}, {fake_path}")
    print(f"  Available files: {sorted(os.listdir(features_dir))}")
    sys.exit(1)

real_feats = np.load(real_path)
fake_feats = np.load(fake_path)
print(f'Training generator: {train_gen}')
print(f'Real features: {real_feats.shape}')
print(f'Fake features: {fake_feats.shape}')

# SimLBR Dataset with Latent Blending Regularization
class SimLBRDataset(TensorDataset):
    def __init__(self, real_features, fake_features, alpha_max=0.8):
        super().__init__(
            torch.from_numpy(real_features).float(),
            torch.from_numpy(fake_features).float(),
        )
        self.n_real = len(real_features)
        self.n_fake = len(fake_features)
        self.alpha_max = alpha_max

    def __len__(self):
        return self.n_real + self.n_fake

    def __getitem__(self, idx):
        if idx < self.n_real:
            label = random.randint(0, 1)
            real_feat = self.tensors[0][idx]
            if label == 0:
                return real_feat, torch.tensor(0)
            else:
                fake_idx = random.randint(0, self.n_fake - 1)
                fake_feat = self.tensors[1][fake_idx]
                alpha = random.random() * (self.alpha_max - 0.5) + 0.5
                blended = alpha * real_feat + (1 - alpha) * fake_feat
                return blended, torch.tensor(1)
        else:
            fake_idx = idx - self.n_real
            return self.tensors[1][fake_idx], torch.tensor(1)

# Model
from method.model import FakeImageDetector
input_dim = real_feats.shape[1]
hidden_dim = 1024
model = FakeImageDetector(input_dim, hidden_dim, dropout=0.3).cuda()
n_params = sum(p.numel() for p in model.parameters())
print(f'Model: {n_params:,} parameters')

# Training
train_dataset = SimLBRDataset(real_feats, fake_feats, alpha_max=0.8)
train_loader = DataLoader(train_dataset, batch_size=500, shuffle=True, num_workers=0)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-2)
criterion = nn.BCEWithLogitsLoss()

os.makedirs('checkpoints/simlbr_genimage', exist_ok=True)
best_acc = 0.0
patience = 3
patience_counter = 0

for epoch in range(10):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for features, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/10'):
        features = features.cuda()
        labels = labels.float().cuda()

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
            'hidden_dim': hidden_dim,
            'train_gen': train_gen,
        }, 'checkpoints/simlbr_genimage/best_model.pt')
        print(f'  Saved best model (acc={acc:.4f})')
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f'Early stopping at epoch {epoch+1}')
            break

print(f'Training complete. Best acc: {best_acc:.4f}')
PYEOF

# =============================================================================
# PHASE 4: Evaluate on all test generators
# =============================================================================
echo ""
echo "=== Phase 4: Evaluating ==="

python3 << 'PYEOF'
import os, sys, json
sys.path.insert(0, '.')
import numpy as np
import torch
from method.model import FakeImageDetector

device = 'cuda'

# Load model
ckpt = torch.load('checkpoints/simlbr_genimage/best_model.pt', map_location=device)
input_dim = ckpt['input_dim']
hidden_dim = ckpt['hidden_dim']
train_gen = ckpt.get('train_gen', 'unknown')

model = FakeImageDetector(input_dim=input_dim, hidden_dim=hidden_dim).cuda()
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f'Model loaded (train_gen={train_gen})')

def evaluate(real_feats, fake_feats):
    with torch.no_grad():
        all_feats = np.concatenate([real_feats, fake_feats], axis=0)
        all_labels = np.concatenate([np.zeros(len(real_feats)), np.ones(len(fake_feats))])
        feats_t = torch.from_numpy(all_feats).float().cuda()
        labels_t = torch.from_numpy(all_labels).long().cuda()
        logits = model(feats_t)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).long()
        acc = (preds == labels_t).float().mean().item() * 100

        real_mask = labels_t == 0
        fake_mask = labels_t == 1
        real_recall = (preds[real_mask] == labels_t[real_mask]).float().mean().item() * 100
        fake_recall = (preds[fake_mask] == labels_t[fake_mask]).float().mean().item() * 100
    return acc, real_recall, fake_recall

# Discover available generators
features_dir = 'data/genimage_features'
available_files = sorted(os.listdir(features_dir))
from collections import defaultdict
by_gen = defaultdict(dict)
for f in available_files:
    if not f.endswith('_features.npy'):
        continue
    base = f.replace('_features.npy', '')
    parts = base.rsplit('_', 1)
    if len(parts) == 2 and parts[1] in ('real', 'fake'):
        gen = parts[0]
        by_gen[gen][parts[1]] = f

generators = sorted(by_gen.keys())
print(f'Available generators: {generators}')
results = {}

for gen in generators:
    if 'real' not in by_gen[gen] or 'fake' not in by_gen[gen]:
        print(f'Warning: {gen} missing real or fake features')
        continue

    real_feats = np.load(os.path.join(features_dir, by_gen[gen]['real']))
    fake_feats = np.load(os.path.join(features_dir, by_gen[gen]['fake']))
    acc, real_recall, fake_recall = evaluate(real_feats, fake_feats)
    results[gen] = {
        'accuracy': round(acc, 2),
        'real_recall': round(real_recall, 2),
        'fake_recall': round(fake_recall, 2),
        'n_samples': int(len(real_feats) + len(fake_feats)),
        'n_real': int(len(real_feats)),
        'n_fake': int(len(fake_feats)),
    }
    print(f'  {gen}: acc={acc:.2f}%, fake_recall={fake_recall:.2f}%, real_recall={real_recall:.2f}%')

# Compute aggregates
if results:
    accuracies = [r['accuracy'] for r in results.values()]
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    wce = np.min(accuracies)
    reliability = (mean_acc - 50) / std_acc if std_acc > 0 else 0

    print(f'\nAggregate metrics:')
    print(f'  Mean accuracy: {mean_acc:.2f}%')
    print(f'  Std: {std_acc:.2f}')
    print(f'  WCE: {wce:.2f}%')
    print(f'  Reliability: {reliability:.2f}')
else:
    print("ERROR: No results computed!")
    sys.exit(1)

# Write scores
scores = {
    'genimage_classification': {
        'generators': results,
        'aggregate': {
            'mean_accuracy': round(mean_acc, 2),
            'std': round(std_acc, 2),
            'wce': round(wce, 2),
            'reliability': round(reliability, 2),
        },
        'mean_accuracy': round(mean_acc, 2),
        'std': round(std_acc, 2),
        'reliability': round(reliability, 2),
        'wce': round(wce, 2),
    }
}
os.makedirs('scoring', exist_ok=True)
with open('scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('\nScores written to scoring/scores.json')
PYEOF

echo ""
echo "=============================================="
echo "Job complete at $(date)"
echo "=============================================="
