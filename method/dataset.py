"""
Data loading for SimLBR fake image detection.

Supports:
- ImageNet (real images) from /home/user/shared/datasets/imagenet/
- GenImage fake images from jzousz/GenImage HuggingFace dataset (zip format)

The paper uses GenImage for evaluation. Here we use:
- ImageNet val set (~50K images) as "real" images
- GenImage SD v1.4 (and other generators) as "fake" images
"""
import os
import zipfile
from pathlib import Path
from typing import Optional, List

from torch.utils.data import Dataset
from PIL import Image


# =============================================================================
# GenImage generators (from jzousz/GenImage on HuggingFace)
# =============================================================================
# Structure: Each generator has images organized as:
#   {generator_key}/imagenet_ai_*.zip
# Each zip contains images extracted to a directory.
#
# Generator mapping: HF key -> display name
GENIMAGE_GENERATORS = {
    'stable_diffusion_v_1_4': 'sd14',
    'BigGAN': 'biggan',
    'Midjourney': 'midjourney',
    'ADM': 'adm',
    'glide': 'glide',
    'wukong': 'wukong',
    'VQDM': 'vqdm',
    'stable_diffusion_v_1_5': 'sd15',
}
GENIMAGE_TRAIN_GENERATOR = 'stable_diffusion_v_1_4'  # SD v1.4 is training source


class ImageNetRealDataset(Dataset):
    """ImageNet dataset used as source of real images."""

    def __init__(
        self,
        root: str = "/home/user/shared/datasets/imagenet",
        split: str = "val",
        transform=None,
        limit: Optional[int] = None,
    ):
        """
        Args:
            root: Path to ImageNet root
            split: 'train' or 'val'
            transform: Image transform
            limit: Limit number of samples
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform or self._default_transform()
        self.images = []
        self.labels = []

        self._load(limit)

    def _default_transform(self):
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def _load(self, limit):
        split_dir = self.root / self.split
        if not split_dir.exists():
            raise FileNotFoundError(f"ImageNet split not found: {split_dir}")

        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.webp']:
                    self.images.append(img_path)
                    self.labels.append(0)
                    if limit and len(self.images) >= limit:
                        break
            if limit and len(self.images) >= limit:
                break

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            image = Image.new('RGB', (224, 224), color=0)
        if self.transform:
            image = self.transform(image)
        return image, label, str(img_path)


class GenImageFakeDataset(Dataset):
    """
    GenImage fake images dataset.

    Assumes images are extracted from the GenImage zip files into a directory
    structure like: {root}/{gen_key}/imagenet_ai_*.jpg
    """

    def __init__(
        self,
        root: str,
        generator: str,  # Display name like 'sd14', 'biggan', etc.
        transform=None,
        limit: Optional[int] = None,
    ):
        """
        Args:
            root: Path to GenImage extracted images
            generator: Generator display name ('sd14', 'biggan', etc.)
            transform: Image transform
            limit: Limit number of samples
        """
        self.root = Path(root)
        self.generator = generator
        self.transform = transform or self._default_transform()
        self.images = []
        self.labels = []

        self._load(limit)

    def _default_transform(self):
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def _load(self, limit):
        gen_dir = self.root / self.generator
        if not gen_dir.exists():
            raise FileNotFoundError(f"GenImage generator not found: {gen_dir}")

        for img_path in sorted(gen_dir.iterdir()):
            if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.webp', '.JPEG']:
                self.images.append(img_path)
                self.labels.append(1)
                if limit and len(self.images) >= limit:
                    break

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            image = Image.new('RGB', (224, 224), color=0)
        if self.transform:
            image = self.transform(image)
        return image, label, str(img_path)


def get_default_transform():
    """Standard preprocessing for DINOv3."""
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
