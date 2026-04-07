"""
DINOv3 feature extraction for SimLBR.

Extracts features from images using a pretrained DINOv3 model.
Features are cached to disk for efficiency.
"""
import os
import torch
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple
from tqdm import tqdm

from method.dataset import GenImageDataset, AIGCDataset, get_default_transform


# DINOv3 model ID on HuggingFace
DINOv3_MODEL_ID = "facebook/dinov3-base"


def load_dinov3(device: str = "cuda") -> torch.nn.Module:
    """Load pretrained DINOv3 model."""
    try:
        from transformers import AutoImageProcessor, AutoModel
    except ImportError:
        raise ImportError(
            "transformers package required. Install with: pip install transformers"
        )

    processor = AutoImageProcessor.from_pretrained(DINOv3_MODEL_ID)
    model = AutoModel.from_pretrained(DINOv3_MODEL_ID)
    model = model.to(device)
    model.eval()
    return model, processor


def extract_features_for_dataset(
    dataset,
    model,
    processor,
    device: str = "cuda",
    batch_size: int = 64,
    desc: str = "Extracting features",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Extract DINOv3 features for all images in a dataset.

    Returns:
        features: (N, D) numpy array of features
        labels: (N,) numpy array of labels
        paths: list of image paths
    """
    all_features = []
    all_labels = []
    all_paths = []

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc):
            images, labels, paths = batch
            images = images.to(device)

            # Process through DINOv3
            inputs = processor(images=images, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)

            # Use CLS token or mean pooling
            feat = outputs.last_hidden_state
            # Mean pooling over spatial dimension
            feat = feat.mean(dim=1)  # (B, D)
            feat = feat.float().cpu().numpy()

            all_features.append(feat)
            all_labels.append(labels.numpy())
            all_paths.extend(paths)

    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return features, labels, all_paths


def extract_and_cache_features(
    dataset_name: str,
    dataset,
    cache_dir: str,
    device: str = "cuda",
    batch_size: int = 64,
    force: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract features for a dataset and cache them to disk.

    Args:
        dataset_name: Name for this dataset (e.g., 'genimage_train_sd14')
        dataset: PyTorch dataset
        cache_dir: Directory to save cached features
        device: Device to use
        batch_size: Batch size for extraction
        force: Overwrite existing cache

    Returns:
        features: (N, D) numpy array
        labels: (N,) numpy array
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    feat_path = cache_dir / f"{dataset_name}_features.npy"
    label_path = cache_dir / f"{dataset_name}_labels.npy"

    if feat_path.exists() and label_path.exists() and not force:
        print(f"Loading cached features from {feat_path}")
        features = np.load(feat_path)
        labels = np.load(label_path)
        return features, labels

    print(f"Extracting features for {dataset_name}...")
    model, processor = load_dinov3(device)

    features, labels, _ = extract_features_for_dataset(
        dataset, model, processor, device, batch_size,
        desc=f"Features: {dataset_name}"
    )

    np.save(feat_path, features)
    np.save(label_path, labels)
    print(f"Cached features to {feat_path} ({features.shape})")

    return features, labels


class FeatureDataset(torch.utils.data.TensorDataset):
    """Dataset backed by pre-extracted features."""

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        super().__init__(
            torch.from_numpy(features).float(),
            torch.from_numpy(labels).long(),
        )

    def get_feature_dim(self) -> int:
        return self.tensors[0].shape[1]
