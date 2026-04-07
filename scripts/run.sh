#!/bin/bash
# SimLBR Reproduction Job - Full pipeline
#
# This script handles the complete pipeline on compute nodes:
# 1. Download datasets and DINOv3 model
# 2. Extract DINOv3 features for all generators
# 3. Train SimLBR with LBR on GenImage
# 4. Evaluate and write scores.json

set -e

cd /home/user

echo "=============================================="
echo "SimLBR Reproduction Job"
echo "Started: $(date)"
echo "=============================================="

# =============================================================================
# PHASE 1: Download data and DINOv3
# =============================================================================
echo ""
echo "=== Phase 1: Downloading DINOv3 and datasets ==="

# 1a. DINOv3
echo "[1a] Loading DINOv3..."
python3 -c "
from transformers import AutoImageProcessor, AutoModel
processor = AutoImageProcessor.from_pretrained('facebook/dinov3-base')
model = AutoModel.from_pretrained('facebook/dinov3-base')
print('DINOv3 ready')
"

# 1b. GenImage dataset
echo "[1b] Downloading GenImage..."
python3 << 'INSPECT'
from datasets import load_dataset
import os

# First, inspect the dataset structure
print("Inspecting GenImage dataset...")
ds = load_dataset('GenImage/GenImage', split='train')
print(f'Columns: {ds.column_names}')
print(f'Size: {len(ds)}')

# Check sources
sources = set()
labels = set()
for item in ds:
    sources.add(item.get('source', 'unknown'))
    labels.add(item['label'])
print(f'Sources: {sorted(sources)}')
print(f'Labels (0=real, 1=fake): {sorted(labels)}')

# Count per source/label
from collections import Counter
counts = Counter()
for item in ds:
    src = item.get('source', 'unknown')
    lbl = item['label']
    counts[(src, lbl)] += 1
print('Counts per source/label:')
for k, v in sorted(counts.items()):
    print(f'  {k}: {v}')
INSPECT

# =============================================================================
# PHASE 2: Download images and extract DINOv3 features
# =============================================================================
echo ""
echo "=== Phase 2: Saving images and extracting DINOv3 features ==="

python3 << 'PYEOF'
import os, sys, torch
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
print("DINOv3 loaded")

from torchvision import transforms
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

os.makedirs('data/genimage_features', exist_ok=True)

# Load and save GenImage dataset
print("Loading GenImage dataset...")
ds = load_dataset('GenImage/GenImage', split='train')

# Check what structure we have
sources = set()
for item in ds:
    sources.add(item.get('source', 'unknown'))
print(f"Sources: {sorted(sources)}")

# For each source, save images and extract features
from collections import defaultdict
source_images = defaultdict(list)
for i, item in enumerate(ds):
    img = item['image']
    label = item['label']  # 0=real, 1=fake
    source = item.get('source', 'unknown')
    source_images[(source, label)].append((i, img))
    if (i + 1) % 10000 == 0:
        print(f"  Loaded {i+1}/{len(ds)}")

# Print summary
for (src, lbl), imgs in sorted(source_images.items()):
    print(f"  {src} (label={lbl}): {len(imgs)} images")

# Process each source
for (source, label), img_list in tqdm(sorted(source_images.items()), desc='Sources'):
    cache_name = f"{source}_real" if label == 0 else f"{source}_fake"
    cache_path = f'data/genimage_features/{cache_name}_features.npy'

    if os.path.exists(cache_path):
        print(f'  Skipping {cache_name} (cached)')
        continue

    all_features = []
    batch_imgs = []

    for idx, img in tqdm(img_list, desc=f'{cache_name}', leave=False):
        try:
            img_rgb = img.convert('RGB')
            img_t = transform(img_rgb)
            batch_imgs.append(img_t)
        except Exception as e:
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
        print(f'  {cache_name}: {features.shape}')

print('Feature extraction complete')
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

# Load training features (sd14 generator = Stable Diffusion v1.4)
# Look for available features
features_dir = 'data/genimage_features'
if not os.path.exists(features_dir):
    print(f"ERROR: Features directory not found: {features_dir}")
    sys.exit(1)

available_files = sorted(os.listdir(features_dir))
print(f"Available feature files: {available_files}")

# Find sd14 features (the training generator)
# The GenImage paper trains on SD v1.4
# Look for files matching sd14 or sd1.4 patterns
sd14_real = None
sd14_fake = None
for f in available_files:
    fname = f.lower()
    if 'sd14' in fname or 'sd1.4' in fname or 'sd_1.4' in fname:
        if '_real_' in f and sd14_real is None:
            sd14_real = f
        elif '_fake_' in f and sd14_fake is None:
            sd14_fake = f

if sd14_real is None or sd14_fake is None:
    # Try to find any real/fake pair for the first available generator
    # Group by generator
    from collections import defaultdict
    by_gen = defaultdict(list)
    for f in available_files:
        parts = f.replace('_features.npy', '').split('_')
        if len(parts) >= 2 and parts[-1] in ('real', 'fake'):
            gen = '_'.join(parts[:-1])
            lbl = parts[-1]
            by_gen[gen].append((lbl, f))

    print(f"Available generators: {sorted(by_gen.keys())}")

    # Use the first generator that has both real and fake
    for gen, files in sorted(by_gen.items()):
        has_real = any(l == 'real' for l, f in files)
        has_fake = any(l == 'fake' for l, f in files)
        if has_real and has_fake:
            sd14_real = next(f for l, f in files if l == 'real')
            sd14_fake = next(f for l, f in files if l == 'fake')
            print(f"Using {gen} as training generator")
            break

if sd14_real is None or sd14_fake is None:
    print(f"ERROR: Could not find training features!")
    print(f"  Real: {sd14_real}, Fake: {sd14_fake}")
    sys.exit(1)

real_feats = np.load(os.path.join(features_dir, sd14_real))
fake_feats = np.load(os.path.join(features_dir, sd14_fake))
print(f'Training generator: {sd14_real.replace("_real_features.npy", "")}')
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
print(f'Model parameters: {sum(p.numel() for p in model.parameters())}')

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
        torch.save(model.state_dict(), 'checkpoints/simlbr_genimage/best_model.pt')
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
model = FakeImageDetector(input_dim=1024, hidden_dim=1024).cuda()
state = torch.load('checkpoints/simlbr_genimage/best_model.pt', map_location=device)
model.load_state_dict(state)
model.eval()
print('Model loaded')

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

# Dynamically discover available generators from feature files
features_dir = 'data/genimage_features'
available_files = sorted(os.listdir(features_dir))
from collections import defaultdict
by_gen = defaultdict(dict)
for f in available_files:
    if not f.endswith('_features.npy'):
        continue
    parts = f.replace('_features.npy', '').split('_')
    if len(parts) >= 2 and parts[-1] in ('real', 'fake'):
        gen = '_'.join(parts[:-1])
        lbl = parts[-1]
        by_gen[gen][lbl] = f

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
        'n_samples': len(real_feats) + len(fake_feats),
        'n_real': len(real_feats),
        'n_fake': len(fake_feats),
    }
    print(f'  {gen}: acc={acc:.2f}, fake_recall={fake_recall:.2f}, real_recall={real_recall:.2f}')

# Compute aggregates
accuracies = [r['accuracy'] for r in results.values()]
mean_acc = np.mean(accuracies)
std_acc = np.std(accuracies)
wce = np.min(accuracies)
reliability = (mean_acc - 50) / std_acc if std_acc > 0 else 0

print(f'\nAggregate:')
print(f'  Mean accuracy: {mean_acc:.2f}%')
print(f'  Std: {std_acc:.2f}')
print(f'  WCE: {wce:.2f}%')
print(f'  Reliability: {reliability:.2f}')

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
