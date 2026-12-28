"""Choose a pretrained network for transfer learning.

Each network is used as it is, to turn every image into a list of numbers. A
logistic regression then learns the categories from these numbers. This is much
faster than a full training, so the five rounds can be compared for every network.

Usage: python -m src.training.compare_backbones D:/breast-mri-data
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.dataset import CATEGORIES, load_pixels
from src.data.index import build_index
from src.data.preprocessing import compute_mean_std
from src.data.split import N_FOLDS, load_folds, split_index
from src.evaluation.metrics import average_per_breast, compute_metrics
from src.models.transfer import BACKBONES, TransferModel
from src.utils.seed import set_seed

RESULT_FILE = Path("results/backbones.json")


@torch.no_grad()
def extract_features(backbone, pixels, mean, std, device, batch_size=64) -> np.ndarray:
    features = []
    for start in range(0, len(pixels), batch_size):
        batch = pixels[start : start + batch_size].to(device).float() / 255
        batch = ((batch - mean) / std).repeat(1, 3, 1, 1)
        features.append(backbone(batch).cpu())
    return torch.cat(features).numpy()


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.training.compare_backbones <dataset folder>")

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index, _ = build_index(sys.argv[1])
    index = index.reset_index(drop=True)
    pixels = load_pixels(index, sys.argv[1])
    labels = index["acr"].map(CATEGORIES.index).to_numpy()
    results = {}

    for name in BACKBONES:
        start = time.time()
        backbone = TransferModel(name).backbone.eval().to(device)
        scores = {"per_image": [], "per_breast": []}

        for test_fold in range(N_FOLDS):
            # The test images are not used to choose the network
            sets = split_index(index, load_folds(), test_fold)
            train, val = sets["train"].index.to_numpy(), sets["val"].index.to_numpy()
            mean, std = compute_mean_std(pixels[train])

            classifier = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000))
            classifier.fit(extract_features(backbone, pixels[train], mean, std, device), labels[train])
            probabilities = classifier.predict_proba(
                extract_features(backbone, pixels[val], mean, std, device)
            )
            per_breast = average_per_breast(sets["val"], labels[val], probabilities)
            scores["per_image"].append(compute_metrics(labels[val], probabilities)["macro_f1"])
            scores["per_breast"].append(compute_metrics(*per_breast)["macro_f1"])

        size = sum(parameter.numel() for parameter in backbone.parameters())
        results[name] = {"parameters": size, "validation_macro_f1": scores}
        image, breast = np.array(scores["per_image"]), np.array(scores["per_breast"])
        print(
            f"{name:<16} {size / 1e6:4.1f} M parameters  macro-F1 per image "
            f"{image.mean():.3f} +/- {image.std(ddof=1):.3f}  per breast "
            f"{breast.mean():.3f} +/- {breast.std(ddof=1):.3f}  ({time.time() - start:.0f} s)",
            flush=True,
        )

    RESULT_FILE.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {RESULT_FILE.as_posix()}")


if __name__ == "__main__":
    main()
