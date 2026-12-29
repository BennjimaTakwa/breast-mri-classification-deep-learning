"""Save the charts of the report in docs/figures. They only contain scores, no medical image.

Usage: python -m src.evaluation.figures
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.plots import (
    plot_confusion_matrices,
    plot_curves_of_all_rounds,
    plot_scores_of_approaches,
)
from src.evaluation.summary import always_acr3_macro_f1, load_results, scores_per_round

APPROACHES = {
    "cnn": "CNN from scratch",
    "transfer": "Transfer learning",
    "fine_tuning": "Fine-tuning",
}
FOLDER = Path("docs/figures")


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    results = {name: load_results(name) for name in APPROACHES}

    figures = {
        "validation_scores": plot_scores_of_approaches(
            {
                title: scores_per_round(results[name])["macro_f1"].tolist()
                for name, title in APPROACHES.items()
            },
            np.mean(always_acr3_macro_f1(results["cnn"])),
        )
    }
    for name in APPROACHES:
        figures[f"curves_{name}"] = plot_curves_of_all_rounds(results[name])

    test = {name: json.loads(Path(f"results/{name}/test.json").read_text()) for name in APPROACHES}
    figures["confusion_final_model"] = plot_confusion_matrices(
        {
            "Per image": test["transfer"]["per_image"]["all_patients"],
            "Per breast": test["transfer"]["per_breast"]["all_patients"],
        }
    )
    for name, figure in figures.items():
        figure.savefig(FOLDER / f"{name}.png", dpi=130)
        print(f"Saved {(FOLDER / name).as_posix()}.png")


if __name__ == "__main__":
    main()
