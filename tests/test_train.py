import numpy as np
import pytest
import torch
from PIL import Image

from src.evaluation.evaluate import load_model
from src.models.build import build_model
from src.training import train as training

BASE = {
    "max_epochs": 2,
    "patience": 8,
    "batch_size": 8,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "dropout": 0.3,
    "seed": 42,
}
CONFIGS = {
    "cnn": {},
    "transfer": {"backbone": "resnet18"},
    "fine_tuning": {"backbone": "resnet18", "fine_tune": True, "fine_tune_learning_rate": 0.0001},
}


@pytest.mark.parametrize("name", CONFIGS)
def test_complete_training(name, tmp_path, monkeypatch):
    """Train on 40 small random images of 10 patients, then load the saved model."""
    rng = np.random.default_rng(0)
    for patient in range(1, 11):
        for image in range(4):
            pixels = rng.integers(0, 255, (31, 23), dtype=np.uint8)
            Image.fromarray(pixels).save(tmp_path / f"ACR{2 + patient % 4}_{patient}_W0_{image}.jpg")

    folds = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
    monkeypatch.setattr(training, "load_folds", lambda: folds)
    monkeypatch.setattr(training, "build_model", lambda config: build_model(config, pretrained=False))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.chdir(tmp_path)

    result = training.train({"name": name, **BASE, **CONFIGS[name]}, str(tmp_path), round_number=1)

    assert len(result["history"]) == 2
    counts = [c["count"] for c in result["validation"]["per_image"]["per_category"].values()]
    assert sum(counts) == 8  # the two validation patients
    model, _ = load_model(tmp_path / "outputs" / name / "round_1.pt")
    assert model(torch.zeros(1, 1, 224, 224)).shape == (1, 4)
