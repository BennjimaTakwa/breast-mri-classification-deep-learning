"""Final evaluation of a model on the test patients.

Run this only when all the choices are made. In each round, the model is tested on
patients that were not used to train it or to choose its best epoch. After the
five rounds, every patient has been tested once.

Usage: python -m src.evaluation.evaluate cnn D:/breast-mri-data
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import BreastDataset, load_pixels
from src.data.index import build_index
from src.data.split import N_FOLDS, load_folds, split_index
from src.evaluation.metrics import LABELS, average_per_breast, compute_metrics
from src.models.build import build_model
from src.training.train import run_epoch

SCORES = ["accuracy", "macro_f1", "weighted_f1"]


def load_model(file: str | Path, device="cpu") -> tuple[nn.Module, dict]:
    """Load a trained model and the values needed to prepare its images."""
    saved = torch.load(file, map_location=device, weights_only=True)
    model = build_model(saved["config"], pretrained=False).to(device)
    model.load_state_dict(saved["weights"])
    return model.eval(), saved


def predict_test_images(name: str, data_dir: str) -> pd.DataFrame:
    """Predict every image with the model that has never seen its patient."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index, _ = build_index(data_dir)
    tables = []
    for test_fold in range(N_FOLDS):
        images = split_index(index, load_folds(), test_fold)["test"]
        model, saved = load_model(f"outputs/{name}/round_{test_fold + 1}.pt", device)
        dataset = BreastDataset(images, load_pixels(images, data_dir), saved["mean"], saved["std"])
        _, labels, probabilities = run_epoch(
            model, DataLoader(dataset, batch_size=64), nn.CrossEntropyLoss(), device
        )
        table = images.reset_index(drop=True).assign(round=test_fold + 1, label=labels)
        tables.append(table.join(pd.DataFrame(probabilities, columns=LABELS)))
    return pd.concat(tables, ignore_index=True)


def score(table: pd.DataFrame, per_breast: bool) -> dict:
    labels, probabilities = table["label"].to_numpy(), table[LABELS].to_numpy()
    if per_breast:
        labels, probabilities = average_per_breast(table, labels, probabilities)
    return compute_metrics(labels, probabilities)


def confidence_interval(
    table: pd.DataFrame, per_breast: bool, repeats: int = 1000, seed: int = 42
) -> list[float]:
    """95% interval of the macro-F1, obtained by drawing the patients again.

    Patients are drawn, not images, because the images of a patient are similar.
    """
    rng = np.random.default_rng(seed)
    if per_breast:
        labels, probabilities = average_per_breast(
            table, table["label"].to_numpy(), table[LABELS].to_numpy()
        )
        patients = table.groupby("breast_id")["patient_id"].first().to_numpy()
    else:
        labels, probabilities = table["label"].to_numpy(), table[LABELS].to_numpy()
        patients = table["patient_id"].to_numpy()

    # One confusion matrix per patient: adding them is much faster than scoring again
    unique, position = np.unique(patients, return_inverse=True)
    matrices = np.zeros((len(unique), len(LABELS), len(LABELS)))
    np.add.at(matrices, (position, labels, probabilities.argmax(axis=1)), 1)

    scores = []
    for _ in range(repeats):
        matrix = matrices[rng.integers(0, len(unique), len(unique))].sum(axis=0)
        correct, total = np.diag(matrix), matrix.sum(axis=0) + matrix.sum(axis=1)
        f1 = np.divide(2 * correct, total, out=np.zeros(len(LABELS)), where=total > 0)
        scores.append(f1.mean())
    return [float(value) for value in np.percentile(scores, [2.5, 97.5])]


def summarize(table: pd.DataFrame) -> dict:
    result = {}
    for level, per_breast in [("per_image", False), ("per_breast", True)]:
        rounds = [score(part, per_breast) for _, part in table.groupby("round")]
        result[level] = {
            "all_patients": score(table, per_breast),
            "macro_f1_interval": confidence_interval(table, per_breast),
            "rounds": [{name: metrics[name] for name in SCORES} for metrics in rounds],
        }
    return result


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("Usage: python -m src.evaluation.evaluate <model name> <dataset folder>")

    name, data_dir = sys.argv[1:]
    table = predict_test_images(name, data_dir)
    table.to_json(f"outputs/{name}/test_predictions.json", orient="records")
    result = summarize(table)
    result_file = Path(f"results/{name}/test.json")
    result_file.write_text(json.dumps(result, indent=2) + "\n")

    for level, values in result.items():
        metrics, (low, high) = values["all_patients"], values["macro_f1_interval"]
        print(
            f"{name} test {level}: accuracy {metrics['accuracy']:.3f}, "
            f"macro-F1 {metrics['macro_f1']:.3f} [{low:.3f}, {high:.3f}]"
        )


if __name__ == "__main__":
    main()
