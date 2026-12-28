"""Load the images of one round and give them to PyTorch in batches."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.preprocessing import compute_mean_std, make_augmentation, prepare_image

CATEGORIES = [2, 3, 4, 5]


def load_pixels(images: pd.DataFrame, data_dir: str | Path) -> torch.Tensor:
    """Read the images once and keep them in memory (about 50 KB each)."""

    def read(relative_path: str) -> np.ndarray:
        with Image.open(Path(data_dir) / relative_path) as image:
            return prepare_image(image)

    with ThreadPoolExecutor() as pool:
        pixels = np.stack(list(pool.map(read, images["path"])))
    return torch.from_numpy(pixels).unsqueeze(1)  # images, channel, height, width


class BreastDataset(Dataset):
    """Images with their category, numbered from 0 (ACR2) to 3 (ACR5)."""

    def __init__(self, images, pixels, mean, std, augment=False):
        self.images = images.reset_index(drop=True)
        self.pixels = pixels
        self.labels = [CATEGORIES.index(acr) for acr in images["acr"]]
        self.mean = mean
        self.std = std
        self.augmentation = make_augmentation() if augment else None

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int]:
        image = self.pixels[position].float() / 255
        if self.augmentation is not None:
            image = self.augmentation(image)
        return (image - self.mean) / self.std, self.labels[position]


def make_datasets(
    sets: dict[str, pd.DataFrame], data_dir: str | Path
) -> dict[str, BreastDataset]:
    """Create the three datasets of a round. Only the training images are augmented."""
    pixels = {name: load_pixels(images, data_dir) for name, images in sets.items()}

    # The validation and test images must not influence the preprocessing
    mean, std = compute_mean_std(pixels["train"])
    return {
        name: BreastDataset(images, pixels[name], mean, std, augment=name == "train")
        for name, images in sets.items()
    }


def make_loaders(
    datasets: dict[str, BreastDataset], batch_size: int = 32, seed: int = 42
) -> dict[str, DataLoader]:
    """Create the batches. Only the training images are shuffled."""
    return {
        name: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=name == "train",
            generator=torch.Generator().manual_seed(seed),
        )
        for name, dataset in datasets.items()
    }
