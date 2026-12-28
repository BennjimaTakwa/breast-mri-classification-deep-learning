"""Prepare the images before giving them to a model."""

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import v2

IMAGE_SIZE = 224


def prepare_image(image: Image.Image) -> np.ndarray:
    """Convert to grayscale, add black borders to make it square, then resize."""
    image = image.convert("L")
    side = max(image.size)
    square = ImageOps.pad(image, (side, side), color=0)
    resized = square.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(resized)


def compute_mean_std(pixels: torch.Tensor) -> tuple[float, float]:
    """Mean and standard deviation of 0-255 pixels, on a 0-1 scale."""
    # Counting each gray level uses much less memory than converting every pixel
    counts = torch.bincount(pixels.flatten(), minlength=256).double()
    levels = torch.arange(256, dtype=torch.float64) / 255
    mean = (counts * levels).sum() / counts.sum()
    variance = (counts * (levels - mean) ** 2).sum() / counts.sum()
    return mean.item(), variance.sqrt().item()


def make_augmentation() -> v2.Compose:
    """Small random changes that keep the breast realistic."""
    return v2.Compose(
        [
            v2.RandomHorizontalFlip(p=0.5),  # a left breast looks like a mirrored right one
            v2.RandomAffine(
                degrees=10,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05),
                interpolation=v2.InterpolationMode.BILINEAR,
            ),
            v2.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    )
