"""Data loaders used by the ImageNet-1K main evaluation."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def _default_preprocess():
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )


class FlexibleImageFolder(Dataset):
    """Load either an ImageFolder tree or a flat directory of images."""

    def __init__(self, root: str | Path, transform=None):
        self.root = Path(root)
        self.transform = transform
        subdirectories = [entry for entry in self.root.iterdir() if entry.is_dir()]
        if subdirectories:
            self.dataset = datasets.ImageFolder(str(self.root), transform=transform)
            self.samples = None
        else:
            self.dataset = None
            self.samples = sorted(
                path
                for path in self.root.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not self.samples:
                raise FileNotFoundError(f"No images found in {self.root}")

    def __len__(self):
        return len(self.dataset) if self.dataset is not None else len(self.samples)

    def __getitem__(self, index):
        if self.dataset is not None:
            return self.dataset[index]
        image = Image.open(self.samples[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, -1


def _loader(dataset, args, batch_size=None):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size or getattr(args, "batch_size", 1024),
        shuffle=False,
        pin_memory=False,
        num_workers=getattr(args, "num_workers", 8),
    )


def set_val_loader(args, preprocess=None):
    """Return the complete ImageNet-1K validation loader."""
    root = Path(args.root).expanduser().resolve() / "imagenet" / "val"
    if not root.is_dir():
        raise FileNotFoundError(f"ImageNet validation directory not found: {root}")
    dataset = datasets.ImageFolder(str(root), transform=preprocess or _default_preprocess())
    return _loader(dataset, args)


def set_ood_loader_ImageNet(args, out_dataset, preprocess=None, batch_size=1024):
    """Return one Standard or OODV1.5 benchmark loader."""
    ood_root = getattr(args, "ood_root", "") or os.environ.get("DNMPL_OOD_ROOT", "")
    if not ood_root:
        raise ValueError("Set --ood-root or DNMPL_OOD_ROOT")
    base = Path(ood_root).expanduser().resolve()

    candidates = {
        "iNaturalist": ("inaturalist", "inaturalist/images"),
        "SUN": ("SUN", "SUN/images"),
        "Places": ("Places", "Places/images"),
        "Textures": ("texture",),
        "SSB-Hard": ("ssb_hard",),
        "NINCO": ("ninco",),
        "OpenImage-O": ("openimage_o",),
    }
    if out_dataset not in candidates:
        raise ValueError(f"Unknown OOD dataset: {out_dataset}")

    root = next(
        (base / relative for relative in candidates[out_dataset] if (base / relative).is_dir()),
        None,
    )
    if root is None:
        checked = ", ".join(str(base / item) for item in candidates[out_dataset])
        raise FileNotFoundError(f"Could not locate {out_dataset}; checked: {checked}")

    transform = preprocess or _default_preprocess()
    if out_dataset in {"iNaturalist", "Places", "Textures"}:
        dataset = datasets.ImageFolder(str(root), transform=transform)
    else:
        dataset = FlexibleImageFolder(root, transform=transform)
    return _loader(dataset, args, batch_size=batch_size)
