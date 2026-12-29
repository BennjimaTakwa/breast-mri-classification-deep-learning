"""Study the mistakes of a model on the test patients.

Reads the predictions saved by src.evaluation.evaluate, so nothing is trained or chosen here.

Usage: python -m src.evaluation.errors fine_tuning
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import LABELS, average_per_breast

SUSPICIOUS = 2  # position of ACR4: ACR4 and ACR5 are the suspicious categories


def load_predictions(name: str, folder: str | Path = "outputs") -> pd.DataFrame:
    """Read the saved test predictions. JSON turns the column numbers into text."""
    table = pd.read_json(Path(folder) / name / "test_predictions.json")
    return table.rename(columns={str(label): label for label in LABELS})


def describe_mistakes(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    """Which mistakes are made, and does the model give them a lower score?"""
    predictions, scores = probabilities.argmax(axis=1), probabilities.max(axis=1)
    distance = np.abs(predictions - labels)
    wrong = distance > 0
    suspicious, called_suspicious = labels >= SUSPICIOUS, predictions >= SUSPICIOUS
    return {
        "count": len(labels),
        "mistakes": int(wrong.sum()),
        "mistakes_with_next_category": int((distance == 1).sum()),
        "suspicious": int(suspicious.sum()),
        "suspicious_found": int((suspicious & called_suspicious).sum()),
        "not_suspicious": int((~suspicious).sum()),
        "false_alarms": int((~suspicious & called_suspicious).sum()),
        "mean_score_when_correct": float(scores[~wrong].mean()) if (~wrong).any() else None,
        "mean_score_when_wrong": float(scores[wrong].mean()) if wrong.any() else None,
    }


def compare_with_chance(table: pd.DataFrame, repeats: int = 5000, seed: int = 42) -> dict:
    """Is the macro-F1 higher than what luck alone would give?

    The categories are shuffled between the breasts many times, while the answers of the
    model stay the same. The p-value is the share of shuffles that score at least as well.
    """
    table = table.assign(answer=table[LABELS].to_numpy().argmax(axis=1))
    breasts = table.groupby("breast_id")
    labels = breasts["label"].first().to_numpy()
    # For each breast, how many images received each answer
    images = pd.crosstab(table["breast_id"], table["answer"]).reindex(columns=LABELS, fill_value=0)
    averages = breasts[LABELS].mean().to_numpy().argmax(axis=1)
    answers = {"per_image": images.to_numpy(), "per_breast": np.eye(len(LABELS))[averages]}

    def macro_f1(labels: np.ndarray, counts: np.ndarray) -> float:
        matrix = np.eye(len(LABELS))[labels].T @ counts
        total = matrix.sum(axis=0) + matrix.sum(axis=1)
        return float((2 * np.diag(matrix) / np.maximum(total, 1)).mean())

    rng = np.random.default_rng(seed)
    shuffles = [rng.permutation(labels) for _ in range(repeats)]
    result = {}
    for level, counts in answers.items():
        score = macro_f1(labels, counts)
        chance = np.array([macro_f1(shuffled, counts) for shuffled in shuffles])
        at_least_as_good = int((chance >= score - 1e-12).sum())
        result[level] = {
            "macro_f1": score,
            "chance_macro_f1": float(chance.mean()),
            "p_value": (at_least_as_good + 1) / (repeats + 1),
        }
    return result


def study_errors(table: pd.DataFrame) -> dict:
    labels, probabilities = table["label"].to_numpy(), table[LABELS].to_numpy()
    correct = pd.Series(probabilities.argmax(axis=1) == labels)
    by_phase = correct.groupby(table["phase"].to_numpy()).mean()
    return {
        "per_image": describe_mistakes(labels, probabilities),
        "per_breast": describe_mistakes(*average_per_breast(table, labels, probabilities)),
        "accuracy_by_phase": {f"W{phase}": float(value) for phase, value in by_phase.items()},
        "compared_with_chance": compare_with_chance(table),
    }


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.evaluation.errors <model name>")

    name = sys.argv[1]
    result = study_errors(load_predictions(name))
    Path(f"results/{name}/errors.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
