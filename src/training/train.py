"""Train a model on one round of the cross-validation.

Only the training and validation patients are used here. The test patients are
kept for the final evaluation.

Usage: python -m src.training.train configs/cnn.json D:/breast-mri-data --round 1
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data.dataset import make_datasets, make_loaders
from src.data.index import build_index
from src.data.split import load_folds, split_index
from src.evaluation.metrics import average_per_breast, compute_metrics
from src.models.build import build_model, build_optimizer
from src.utils.seed import set_seed


def run_epoch(model, loader, loss_function, device, optimizer=None):
    """Go through all the images once. The model only learns if an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    total_loss, all_labels, all_probabilities = 0.0, [], []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            scores = model(images)
            loss = loss_function(scores, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            all_labels.append(labels.cpu())
            all_probabilities.append(scores.detach().softmax(dim=1).cpu())

    labels = torch.cat(all_labels).numpy()
    return total_loss / len(labels), labels, torch.cat(all_probabilities).numpy()


def train(config: dict, data_dir: str, round_number: int) -> dict:
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    index, _ = build_index(data_dir)
    sets = split_index(index, load_folds(), test_fold=round_number - 1)
    del sets["test"]
    datasets = make_datasets(sets, data_dir)
    loaders = make_loaders(datasets, config["batch_size"], config["seed"])

    model = build_model(config).to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config)

    model_file = Path("outputs") / config["name"] / f"round_{round_number}.pt"
    model_file.parent.mkdir(parents=True, exist_ok=True)
    history, best = [], {"macro_f1": -1.0}
    start = time.time()

    for epoch in range(1, config["max_epochs"] + 1):
        train_loss, labels, probabilities = run_epoch(
            model, loaders["train"], loss_function, device, optimizer
        )
        train_metrics = compute_metrics(labels, probabilities)
        val_loss, labels, probabilities = run_epoch(model, loaders["val"], loss_function, device)
        val_metrics = compute_metrics(labels, probabilities)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_accuracy": train_metrics["accuracy"],
                "val_accuracy": val_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )
        print(
            f"Epoch {epoch:2d}  loss {train_loss:.3f} / {val_loss:.3f}  "
            f"macro-F1 {train_metrics['macro_f1']:.3f} / {val_metrics['macro_f1']:.3f}  "
            f"({time.time() - start:.0f} s)",
            flush=True,
        )

        if val_metrics["macro_f1"] > best["macro_f1"]:
            per_breast = average_per_breast(datasets["val"].images, labels, probabilities)
            best = {
                "epoch": epoch,
                "macro_f1": val_metrics["macro_f1"],
                "per_image": val_metrics,
                "per_breast": compute_metrics(*per_breast),
            }
            torch.save(
                {
                    "weights": model.state_dict(),
                    "config": config,
                    "mean": datasets["train"].mean,
                    "std": datasets["train"].std,
                },
                model_file,
            )
        elif epoch - best["epoch"] >= config["patience"]:
            print(f"No improvement for {config['patience']} epochs, training stopped.")
            break

    return {
        "round": round_number,
        "config": config,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trained_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "seconds": round(time.time() - start),
        "best_epoch": best["epoch"],
        "validation": {"per_image": best["per_image"], "per_breast": best["per_breast"]},
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("data_dir")
    parser.add_argument("--round", type=int, choices=range(1, 6), required=True)
    arguments = parser.parse_args()

    config = json.loads(arguments.config.read_text())
    result = train(config, arguments.data_dir, arguments.round)

    result_file = Path("results") / config["name"] / f"round_{arguments.round}.json"
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(result, indent=2) + "\n")

    print(f"\nBest epoch: {result['best_epoch']}")
    for level, metrics in result["validation"].items():
        print(f"Validation {level}: accuracy {metrics['accuracy']:.3f}, macro-F1 {metrics['macro_f1']:.3f}")
    print(f"Saved {result_file.as_posix()}")


if __name__ == "__main__":
    main()
