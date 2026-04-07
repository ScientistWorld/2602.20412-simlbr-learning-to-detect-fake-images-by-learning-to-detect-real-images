"""
Data loading for SimLBR fake image detection.

Supports GenImage and AIGC datasets. Each dataset has real images and
fake images from multiple generators. During training we use a single
source generator; at test time we evaluate across all generators.
"""
import os
import json
from pathlib import Path
from typing import Optional, List, Tuple, Dict

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms


# =============================================================================
# GenImage dataset
# =============================================================================
# GenImage structure (HuggingFace: GenImage/GenImage):
#   train/real/         - real training images
#   train/<generator>/  - fake images from each generator
#   val/real/           - real validation images
#   val/<generator>/    - fake validation images per generator
#   test/<generator>/   - test images per generator (real + fake mixed or separate)

GENIMAGE_GENERATORS = [
    "midjourney", "sd15", "adm", "glide", "wukong", "vqdm", "biggan"
]
GENIMAGE_TRAIN_GENERATOR = "sd14"  # SD v1.4 is the training source
GENIMAGE_ALL_GENERATORS = [GENIMAGE_TRAIN_GENERATOR] + GENIMAGE_GENERATORS


# =============================================================================
# AIGC dataset
# =============================================================================
# AIGC structure (HuggingFace: AIGCDetect23/AIGCDetect23):
#   train/real/
#   train/<generator>/
#   val/real/
#   val/<generator>/
#   test/<generator>/

AIGC_GENERATORS = [
    "stylegan", "biggan", "cyclegan", "stargan", "gaugan",
    "stylegan2", "wfir", "adm", "glide", "midjourney",
    "sd14", "sd15", "vqdm", "wukong", "dalle2"
]
AIGC_TRAIN_GENERATOR = "progan"


class GenImageDataset(Dataset):
    """GenImage dataset for fake image detection."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        generator: Optional[str] = None,
        transform=None,
        limit: Optional[int] = None,
        label_type: Optional[str] = None,
    ):
        """
        Args:
            root: Path to GenImage dataset root
            split: 'train', 'val', or 'test'
            generator: Specific generator to load. If None, loads all.
            transform: Image transform
            limit: Limit number of samples per class (for quick testing)
            label_type: 'real', 'fake', or None (both)
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform or self._default_transform()
        self.images = []
        self.labels = []  # 0 = real, 1 = fake

        self._load(generator, limit, label_type)

    def _default_transform(self):
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def _load(self, generator, limit, label_type):
        split_dir = self.root / self.split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split dir not found: {split_dir}")

        # Load real images
        if label_type in [None, "real"]:
            real_dir = split_dir / "real"
            if real_dir.exists():
                real_images = sorted(list(real_dir.glob("*")))
                if limit:
                    real_images = real_images[:limit]
                for img_path in real_images:
                    if img_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                        self.images.append(img_path)
                        self.labels.append(0)

        # Load fake images
        if label_type in [None, "fake"]:
            if generator:
                gens = [generator]
            else:
                gens = GENIMAGE_ALL_GENERATORS

            for gen in gens:
                if gen == "real":
                    continue
                gen_dir = split_dir / gen
                if gen_dir.exists():
                    fake_images = sorted(list(gen_dir.glob("*")))
                    if limit:
                        fake_images = fake_images[:limit]
                    for img_path in fake_images:
                        if img_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                            self.images.append(img_path)
                            self.labels.append(1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            # Return a blank image if loading fails
            image = Image.new("RGB", (224, 224), color=0)
        if self.transform:
            image = self.transform(image)
        return image, label, str(img_path)


class AIGCDataset(Dataset):
    """AIGC dataset for fake image detection."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        generator: Optional[str] = None,
        transform=None,
        limit: Optional[int] = None,
        label_type: Optional[str] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.transform = transform or self._default_transform()
        self.images = []
        self.labels = []

        self._load(generator, limit, label_type)

    def _default_transform(self):
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def _load(self, generator, limit, label_type):
        split_dir = self.root / self.split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split dir not found: {split_dir}")

        # Real images
        if label_type in [None, "real"]:
            real_dir = split_dir / "0_real"
            if real_dir.exists():
                real_images = sorted(list(real_dir.glob("*")))
                if limit:
                    real_images = real_images[:limit]
                for img_path in real_images:
                    if img_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                        self.images.append(img_path)
                        self.labels.append(0)

        # Fake images
        if label_type in [None, "fake"]:
            if generator:
                gens = [generator]
            else:
                gens = AIGC_GENERATORS + [AIGC_TRAIN_GENERATOR]

            for gen in gens:
                if gen in ("0_real", "real"):
                    continue
                gen_dir = split_dir / gen
                if gen_dir.exists():
                    fake_images = sorted(list(gen_dir.glob("*")))
                    if limit:
                        fake_images = fake_images[:limit]
                    for img_path in fake_images:
                        if img_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                            self.images.append(img_path)
                            self.labels.append(1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), color=0)
        if self.transform:
            image = self.transform(image)
        return image, label, str(img_path)


def get_default_transform():
    """Standard preprocessing for DINOv3."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_dataloader(
    dataset: Dataset,
    batch_size: int = 64,
    shuffle: bool = False,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
