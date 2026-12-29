"""Charts used to read the results of a training."""

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.metrics import NAMES

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"


def plot_learning_curves(result: dict) -> plt.Figure:
    """Loss and macro-F1 after each epoch, for the training and validation images."""
    history = result["history"]
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    for axis, metric, title in [(axes[0], "loss", "Loss"), (axes[1], "macro_f1", "Macro-F1")]:
        for name, label, color in [("train", "Training", BLUE), ("val", "Validation", ORANGE)]:
            values = [row[f"{name}_{metric}"] for row in history]
            axis.plot(epochs, values, color=color, linewidth=2, label=label)
        axis.axvline(result["best_epoch"], color=GRAY, linewidth=1.5, linestyle=(0, (6, 4)))
        axis.set_title(f"{title} (dashed line: model kept, epoch {result['best_epoch']})")
        axis.set_xlabel("Epoch")
        axis.xaxis.get_major_locator().set_params(integer=True)
        axis.set_ylim(0, 1 if metric == "macro_f1" else None)
        axis.legend(frameon=False)
    figure.tight_layout()
    return figure


def plot_confusion_matrices(metrics_by_title: dict[str, dict]) -> plt.Figure:
    """One matrix per title. The colour is the share of each true category."""
    figure, axes = plt.subplots(
        1, len(metrics_by_title), figsize=(4.6 * len(metrics_by_title), 4), squeeze=False
    )
    for axis, (title, metrics) in zip(axes[0], metrics_by_title.items()):
        counts = np.array(metrics["confusion_matrix"])
        shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for (row, column), count in np.ndenumerate(counts):
            color = "white" if shares[row, column] > 0.5 else "#191919"
            axis.text(column, row, f"{count:,}", ha="center", va="center", color=color)
        axis.set_xticks(range(4), NAMES)
        axis.set_yticks(range(4), NAMES)
        axis.set_xlabel("Predicted category")
        axis.set_ylabel("True category")
        axis.set_title(title)
        axis.grid(False)
        axis.spines[:].set_visible(False)
    figure.tight_layout()
    return figure


def plot_curves_of_all_rounds(results: list[dict]) -> plt.Figure:
    """Training and validation macro-F1 of each round, on the same scale."""
    figure, axes = plt.subplots(1, len(results), figsize=(2.5 * len(results), 3), sharey=True)
    for axis, result in zip(np.atleast_1d(axes), results):
        epochs = [row["epoch"] for row in result["history"]]
        for name, label, color in [("train", "Training", BLUE), ("val", "Validation", ORANGE)]:
            values = [row[f"{name}_macro_f1"] for row in result["history"]]
            axis.plot(epochs, values, color=color, linewidth=2, label=label)
        axis.axvline(result["best_epoch"], color=GRAY, linewidth=1.5, linestyle=(0, (6, 4)))
        axis.set_title(f"Round {result['round']}")
        axis.set_xlabel("Epoch")
        axis.xaxis.get_major_locator().set_params(integer=True)
        axis.set_ylim(0, 1)
    np.atleast_1d(axes)[0].set_ylabel("Macro-F1")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncols=2, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    return figure


def plot_scores_of_approaches(scores: dict[str, list[float]], reference: float) -> plt.Figure:
    """One point per round and a thick mark for the average, for each approach."""
    figure, axis = plt.subplots(figsize=(7, 0.8 * len(scores) + 1.2))
    for row, values in enumerate(scores.values()):
        axis.plot(values, [row] * len(values), "o", color=BLUE, alpha=0.55, markersize=9)
        axis.plot([np.mean(values)] * 2, [row - 0.28, row + 0.28], color="#191919", linewidth=3)
        axis.annotate(f"{np.mean(values):.3f}", (np.mean(values), row - 0.32), ha="center")
    axis.axvline(reference, color=GRAY, linewidth=1.5, linestyle=(0, (6, 4)))
    axis.annotate("always ACR3", (reference, len(scores) - 0.55), xytext=(5, 0),
                  textcoords="offset points", color=GRAY)
    axis.set_yticks(range(len(scores)), scores)
    axis.set_ylim(len(scores) - 0.4, -0.7)
    axis.set_xlim(0, max(0.6, *(max(values) + 0.05 for values in scores.values())))
    axis.set_xlabel("Validation macro-F1 (points: the five rounds, mark: average)")
    axis.grid(False, axis="y")
    figure.tight_layout()
    return figure
