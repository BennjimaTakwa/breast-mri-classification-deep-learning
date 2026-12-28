"""Save two figures to look at the images: the phases, and the preprocessing.

The figures contain medical images: they are saved in outputs/, which Git ignores.

Usage: python -m src.data.samples D:/breast-mri-data
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

from src.data.index import build_index
from src.data.preprocessing import make_augmentation, prepare_image
from src.utils.seed import set_seed

CATEGORIES = [2, 3, 4, 5]
PHASES = [0, 2, 4, 7]
OUTPUT_DIR = Path("outputs")


def middle_images(index, acr):
    """Images at the middle position of the first breast of a category, by phase."""
    breast_id = index.loc[index["acr"] == acr, "breast_id"].iloc[0]
    breast = index[index["breast_id"] == breast_id]
    middle = int(breast["image_index"].median())
    return breast_id, breast[breast["image_index"] == middle].set_index("phase")["path"]


def save_grid(rows, titles, filename):
    """Save a grid of images. Each row is a label and a list of images."""
    figure, axes = plt.subplots(len(rows), len(titles), figsize=(2 * len(titles), 11))
    for row_axes, (label, images) in zip(axes, rows):
        row_axes[0].set_ylabel(label)
        for axis, title, image in zip(row_axes, titles, images):
            axis.set_title(title)
            axis.set_xticks([])
            axis.set_yticks([])
            if image is not None:
                axis.imshow(image, cmap="gray", vmin=0, vmax=255)

    OUTPUT_DIR.mkdir(exist_ok=True)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / filename, dpi=120)
    plt.close(figure)
    print(f"Saved {(OUTPUT_DIR / filename).as_posix()}")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.data.samples <dataset folder>")

    set_seed(42)
    data_dir = Path(sys.argv[1])
    index, _ = build_index(data_dir)
    augment = make_augmentation()

    phase_rows, preprocessing_rows = [], []
    for acr in CATEGORIES:
        breast_id, paths = middle_images(index, acr)
        phase_rows.append(
            (breast_id, [Image.open(data_dir / paths[p]) if p in paths else None for p in PHASES])
        )

        original = Image.open(data_dir / paths.iloc[-1])
        prepared = prepare_image(original)
        tensor = torch.from_numpy(prepared.copy()).unsqueeze(0).float() / 255
        random_versions = [augment(tensor)[0].numpy() * 255 for _ in range(3)]
        preprocessing_rows.append((breast_id, [original, prepared, *random_versions]))

    save_grid(phase_rows, [f"W{phase}" for phase in PHASES], "samples.png")
    titles = ["Original", "Prepared", "Random 1", "Random 2", "Random 3"]
    save_grid(preprocessing_rows, titles, "preprocessing.png")


if __name__ == "__main__":
    main()
