import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation.evaluate import confidence_interval, load_model, score, summarize
from src.evaluation.metrics import LABELS
from src.models.cnn import SmallCNN


def make_table(correct_share, seed=0):
    """20 patients with one breast and 10 images each, in 5 rounds."""
    rng = np.random.default_rng(seed)
    rows = []
    for patient in range(20):
        label = patient % 4
        for _ in range(10):
            answer = label if rng.random() < correct_share else (label + 1) % 4
            rows.append([patient, f"b{patient}", patient % 5 + 1, label, *np.eye(4)[answer]])
    return pd.DataFrame(rows, columns=["patient_id", "breast_id", "round", "label", *LABELS])


def test_perfect_model():
    result = summarize(make_table(1.0))
    assert result["per_image"]["all_patients"]["macro_f1"] == 1
    assert len(result["per_breast"]["rounds"]) == 5


def test_interval_contains_the_score():
    table = make_table(0.7)
    for per_breast in (False, True):
        low, high = confidence_interval(table, per_breast)
        assert low <= score(table, per_breast)["macro_f1"] <= high
    assert confidence_interval(table, False) == confidence_interval(table, False)


def test_saved_model_gives_the_same_scores(tmp_path):
    model = SmallCNN(dropout=0.3).eval()
    torch.save({"weights": model.state_dict(), "config": {"dropout": 0.3}}, tmp_path / "model.pt")
    images = torch.randn(2, 1, 64, 64)
    loaded, _ = load_model(tmp_path / "model.pt")
    assert loaded(images).detach().numpy() == pytest.approx(model(images).detach().numpy())
