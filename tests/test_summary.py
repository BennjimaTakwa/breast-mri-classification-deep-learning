import json

import numpy as np
import pytest

from src.evaluation.metrics import compute_metrics
from src.evaluation.summary import always_acr3_macro_f1, load_results, scores_per_round


@pytest.fixture
def folder(tmp_path):
    """Round 1 is always right, round 2 always answers ACR3."""
    labels = np.array([0, 1, 1, 2, 3])
    (tmp_path / "demo").mkdir()
    for number, predictions in [(2, [1, 1, 1, 1, 1]), (1, labels)]:
        metrics = compute_metrics(labels, np.eye(4)[predictions])
        result = {"round": number, "best_epoch": 3, "validation": {"per_image": metrics}}
        (tmp_path / "demo" / f"round_{number}.json").write_text(json.dumps(result))
    return tmp_path


def test_rounds_are_read_in_order(folder):
    scores = scores_per_round(load_results("demo", folder))
    assert scores.index.tolist() == [1, 2]
    assert scores.loc[1, "macro_f1"] == 1
    assert scores.loc[2, "f1_ACR5"] == 0


def test_reference_matches_a_model_that_always_answers_acr3(folder):
    results = load_results("demo", folder)
    expected = scores_per_round(results).loc[2, "macro_f1"]
    assert always_acr3_macro_f1(results) == pytest.approx([expected, expected])


def test_missing_results(tmp_path):
    with pytest.raises(FileNotFoundError, match="No results for cnn"):
        load_results("cnn", tmp_path)
