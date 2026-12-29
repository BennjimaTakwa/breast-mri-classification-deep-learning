"""Explain test images with Grad-CAM: correct answers, mistakes, and the background.

The figure contains medical images: it is saved in outputs/, which Git ignores.
Only the numbers are saved in results/.

Usage: python -m src.explainability.examples fine_tuning D:/breast-mri-data
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.preprocessing import prepare_image
from src.evaluation.evaluate import load_model
from src.evaluation.metrics import LABELS, NAMES
from src.explainability.gradcam import grad_cam

DARK = 10  # gray level under which a pixel is considered as background


def background_share(pixels: np.ndarray, heatmap: np.ndarray) -> tuple[float, float]:
    """Share of the heatmap on the background, and share of the image that is background."""
    dark = pixels < DARK
    return float(heatmap[dark].sum() / max(heatmap.sum(), 1e-8)), float(dark.mean())


def choose_examples(table: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """One correct and one wrong image per category, drawn at random."""
    chosen = []
    for correct in (True, False):
        for label in LABELS:
            rows = table[(table["label"] == label) & (table["correct"] == correct)]
            if len(rows):
                chosen.append(rows.sample(1, random_state=seed))
    return pd.concat(chosen)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("Usage: python -m src.explainability.examples <model name> <dataset folder>")

    name, data_dir = sys.argv[1], Path(sys.argv[2])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table = pd.read_json(f"outputs/{name}/test_predictions.json")
    table.columns = [int(column) if str(column).isdigit() else column for column in table.columns]
    table["prediction"] = table[LABELS].to_numpy().argmax(axis=1)
    table["correct"] = table["prediction"] == table["label"]
    models = {number: load_model(f"outputs/{name}/round_{number}.pt", device) for number in range(1, 6)}

    def explain(row):
        model, saved = models[row["round"]]
        with Image.open(data_dir / row["path"]) as image:
            pixels = prepare_image(image)
        normalized = (torch.from_numpy(pixels.copy()).float() / 255 - saved["mean"]) / saved["std"]
        heatmap, _ = grad_cam(model, normalized.unsqueeze(0).to(device))
        return pixels, heatmap

    # Average over 10 random images per breast, so that every breast counts the same
    sample = table.groupby("breast_id").sample(10, random_state=42)
    shares = [background_share(*explain(row)) for _, row in sample.iterrows()]
    sample[["heatmap", "image"]] = shares
    result = {
        "images": len(sample),
        "background_share_of_heatmap": float(sample["heatmap"].mean()),
        "background_share_of_image": float(sample["image"].mean()),
        "heatmap_when_correct": float(sample.loc[sample["correct"], "heatmap"].mean()),
        "heatmap_when_wrong": float(sample.loc[~sample["correct"], "heatmap"].mean()),
    }
    Path(f"results/{name}/gradcam.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

    examples = choose_examples(table)
    figure, axes = plt.subplots(2, len(examples), figsize=(2.3 * len(examples), 5.4))
    for column, (_, row) in enumerate(examples.iterrows()):
        pixels, heatmap = explain(row)
        for axis in axes[:, column]:
            axis.imshow(pixels, cmap="gray", vmin=0, vmax=255)
            axis.axis("off")
        axes[1, column].imshow(heatmap, cmap="inferno", alpha=0.6 * heatmap)
        verdict = "Correct" if row["correct"] else "Wrong"
        axes[0, column].set_title(
            f"{verdict}\ntrue {NAMES[row['label']]}, predicted {NAMES[row['prediction']]}", fontsize=8
        )
    figure.tight_layout()
    output = Path(f"outputs/{name}/gradcam.png")
    figure.savefig(output, dpi=130)
    print(f"Saved {output.as_posix()}")


if __name__ == "__main__":
    main()
