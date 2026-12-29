import numpy as np
import pandas as pd

from src.evaluation.errors import describe_mistakes, load_predictions, study_errors
from src.evaluation.metrics import LABELS


def make_table():
    """Four breasts with two images each. Answers: right, ACR4 for ACR3, ACR2 for ACR5, right."""
    rows = []
    for breast, (label, answer) in enumerate([(0, 0), (1, 2), (3, 0), (3, 3)]):
        for phase in (0, 1):
            scores = np.full(4, 0.1)
            scores[answer] = 0.7
            rows.append([f"b{breast}", phase, label, *scores])
    return pd.DataFrame(rows, columns=["breast_id", "phase", "label", *LABELS])


def test_mistakes_are_counted():
    result = study_errors(make_table())
    breasts = result["per_breast"]
    assert (breasts["count"], breasts["mistakes"], breasts["mistakes_with_next_category"]) == (4, 2, 1)
    assert (breasts["suspicious"], breasts["suspicious_found"]) == (2, 1)
    assert (breasts["not_suspicious"], breasts["false_alarms"]) == (2, 1)
    assert result["per_image"]["mistakes"] == 4
    assert result["accuracy_by_phase"] == {"W0": 0.5, "W1": 0.5}


def test_perfect_model_has_no_wrong_score():
    result = describe_mistakes(np.array([0, 1]), np.eye(4)[[0, 1]])
    assert result["mistakes"] == 0
    assert result["mean_score_when_wrong"] is None


def test_saved_predictions_are_read_back(tmp_path):
    (tmp_path / "model").mkdir()
    table = make_table()
    table.to_json(tmp_path / "model" / "test_predictions.json", orient="records")
    pd.testing.assert_frame_equal(load_predictions("model", tmp_path), table)
