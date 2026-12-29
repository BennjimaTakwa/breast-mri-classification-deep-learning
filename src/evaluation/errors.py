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


def study_errors(table: pd.DataFrame) -> dict:
    labels, probabilities = table["label"].to_numpy(), table[LABELS].to_numpy()
    correct = pd.Series(probabilities.argmax(axis=1) == labels)
    by_phase = correct.groupby(table["phase"].to_numpy()).mean()
    return {
        "per_image": describe_mistakes(labels, probabilities),
        "per_breast": describe_mistakes(*average_per_breast(table, labels, probabilities)),
        "accuracy_by_phase": {f"W{phase}": float(value) for phase, value in by_phase.items()},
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
