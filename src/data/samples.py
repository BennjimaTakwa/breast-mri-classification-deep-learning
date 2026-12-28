"""Save a figure with one example breast per category, at four phases.

The figure contains medical images: it is saved in outputs/, which Git ignores.

Usage: python -m src.data.samples D:/breast-mri-data
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from src.data.index import build_index

PHASES = [0, 2, 4, 7]


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.data.samples <dataset folder>")

    data_dir = Path(sys.argv[1])
    index, _ = build_index(data_dir)
    figure, axes = plt.subplots(4, len(PHASES), figsize=(8, 11))

    for row, acr in enumerate([2, 3, 4, 5]):
        breast_id = index.loc[index["acr"] == acr, "breast_id"].iloc[0]
        breast = index[index["breast_id"] == breast_id]
        middle = int(breast["image_index"].median())

        for column, phase in enumerate(PHASES):
            axis = axes[row, column]
            axis.set_xticks([])
            axis.set_yticks([])
            match = breast[(breast["phase"] == phase) & (breast["image_index"] == middle)]
            if not match.empty:
                with Image.open(data_dir / match["path"].iloc[0]) as image:
                    axis.imshow(image, cmap="gray", vmin=0, vmax=255)
            axis.set_title(f"W{phase}")
        axes[row, 0].set_ylabel(breast_id)

    output = Path("outputs/samples.png")
    output.parent.mkdir(exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=120)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
