"""Average the validation scores of a model over the five rounds.

Usage: python -m src.evaluation.summary cnn
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import NAMES


def load_results(name: str, folder: str | Path = "results") -> list[dict]:
    """Read the saved rounds of a model, in order."""
    files = sorted((Path(folder) / name).glob("round_*.json"))
    if not files:
        raise FileNotFoundError(f"No results for {name} in {folder}")
    return [json.loads(file.read_text()) for file in files]


def scores_per_round(results: list[dict], level: str = "per_image") -> pd.DataFrame:
    """One row per round, with the main scores and the F1 of each category."""
    rows = []
    for result in results:
        metrics = result["validation"][level]
        row = {"round": result["round"], "best_epoch": result["best_epoch"]}
        row |= {score: metrics[score] for score in ("accuracy", "macro_f1", "weighted_f1")}
        row |= {f"f1_{name}": metrics["per_category"][name]["f1"] for name in NAMES}
        rows.append(row)
    return pd.DataFrame(rows).set_index("round")


def always_acr3_macro_f1(results: list[dict], level: str = "per_image") -> list[float]:
    """Macro-F1 of a model that always answers ACR3, for each round."""
    scores = []
    for result in results:
        counts = [c["count"] for c in result["validation"][level]["per_category"].values()]
        share = counts[NAMES.index("ACR3")] / sum(counts)
        scores.append(2 * share / (1 + share) / len(NAMES))
    return scores


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.evaluation.summary <model name>")

    results = load_results(sys.argv[1])
    for level in ("per_image", "per_breast"):
        scores = scores_per_round(results, level)
        print(f"\nValidation, {level.replace('_', ' ')}")
        print(scores.round(3).to_string())
        macro_f1 = scores["macro_f1"]
        print(f"Macro-F1: {macro_f1.mean():.3f} +/- {macro_f1.std():.3f}")
        print(f"Always answering ACR3: {np.mean(always_acr3_macro_f1(results, level)):.3f}")


if __name__ == "__main__":
    main()
