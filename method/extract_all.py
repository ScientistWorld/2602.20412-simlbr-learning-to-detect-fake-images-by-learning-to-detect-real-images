"""
Extract DINOv3 features for all generators in a dataset.

Usage:
    python -m method.extract_all --dataset genimage --features_dir data/genimage_features \
        --generators "sd14 midjourney sd15 adm glide wukong vqdm biggan" --split train
"""
import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from method.dataset import GenImageDataset, AIGCDataset, get_default_transform
from method.extract_features import load_dinov3


def extract_for_generator(
    gen_name: str,
    dataset_name: str,
    features_dir: str,
    split: str,
    model,
    processor,
    device: str = "cuda",
    batch_size: int = 64,
):
    """Extract features for real and fake images of a generator."""
    transform = get_default_transform()

    # Real images
    real_cache = f"{features_dir}/{gen_name}_real_features.npy"
    if not os.path.exists(real_cache):
        try:
            if dataset_name == "genimage":
                dataset = GenImageDataset(
                    root=f"data/{dataset_name}",
                    split=split,
                    generator=gen_name,
                    label_type="real",
                    transform=transform,
                )
            else:
                dataset = AIGCDataset(
                    root=f"data/{dataset_name}",
                    split=split,
                    generator=gen_name,
                    label_type="real",
                    transform=transform,
                )
        except Exception as e:
            print(f"  Warning: Could not load {gen_name} real: {e}")
            return

        if len(dataset) > 0:
            all_features = []
            all_labels = []
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

            with torch.no_grad():
                for batch in loader:
                    images, labels, _ = batch
                    images = images.to(device)
                    inputs = processor(images=images, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    outputs = model(**inputs)
                    feat = outputs.last_hidden_state.mean(dim=1).float().cpu().numpy()
                    all_features.append(feat)
                    all_labels.append(labels.numpy())

            features = np.concatenate(all_features, axis=0)
            labels = np.concatenate(all_labels, axis=0)
            np.save(real_cache, features)
            np.save(real_cache.replace("_features", "_labels"), labels)
            print(f"  {gen_name}/real: {features.shape}")

    # Fake images
    fake_cache = f"{features_dir}/{gen_name}_fake_features.npy"
    if not os.path.exists(fake_cache):
        try:
            if dataset_name == "genimage":
                dataset = GenImageDataset(
                    root=f"data/{dataset_name}",
                    split=split,
                    generator=gen_name,
                    label_type="fake",
                    transform=transform,
                )
            else:
                dataset = AIGCDataset(
                    root=f"data/{dataset_name}",
                    split=split,
                    generator=gen_name,
                    label_type="fake",
                    transform=transform,
                )
        except Exception as e:
            print(f"  Warning: Could not load {gen_name} fake: {e}")
            return

        if len(dataset) > 0:
            all_features = []
            all_labels = []
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

            with torch.no_grad():
                for batch in loader:
                    images, labels, _ = batch
                    images = images.to(device)
                    inputs = processor(images=images, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    outputs = model(**inputs)
                    feat = outputs.last_hidden_state.mean(dim=1).float().cpu().numpy()
                    all_features.append(feat)
                    all_labels.append(labels.numpy())

            features = np.concatenate(all_features, axis=0)
            labels = np.concatenate(all_labels, axis=0)
            np.save(fake_cache, features)
            np.save(fake_cache.replace("_features", "_labels"), labels)
            print(f"  {gen_name}/fake: {features.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["genimage", "aigc"])
    parser.add_argument("--features_dir", type=str, required=True)
    parser.add_argument("--generators", type=str, required=True,
                       help="Space-separated list of generator names")
    parser.add_argument("--split", type=str, default="train",
                       choices=["train", "val", "test"])
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    os.makedirs(args.features_dir, exist_ok=True)

    print(f"Loading DINOv3 model...")
    model, processor = load_dinov3(args.device)
    model.eval()

    generators = args.generators.split()
    print(f"Extracting features for {len(generators)} generators...")

    for gen in tqdm(generators, desc="Generators"):
        extract_for_generator(
            gen, args.dataset, args.features_dir, args.split,
            model, processor, args.device, args.batch_size
        )

    print("Feature extraction complete!")


if __name__ == "__main__":
    main()
