import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src.evaluation.metrics import average_per_breast, compute_metrics
from src.models.cnn import SmallCNN
from src.training.train import run_epoch


def test_model_gives_one_score_per_category():
    assert SmallCNN()(torch.randn(2, 1, 224, 224)).shape == (2, 4)


def test_model_can_learn_a_few_images():
    """A correct model and training loop must be able to memorize 8 images."""
    torch.manual_seed(0)
    images, labels = torch.randn(8, 1, 64, 64), torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    model, loss_function = SmallCNN(dropout=0.0), nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = [
        run_epoch(model, [(images, labels)], loss_function, "cpu", optimizer)[0] for _ in range(40)
    ]
    assert losses[-1] < 0.1 < losses[0]


def test_model_does_not_learn_without_optimizer():
    model = SmallCNN()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    batch = (torch.randn(4, 1, 64, 64), torch.tensor([0, 1, 2, 3]))
    run_epoch(model, [batch], nn.CrossEntropyLoss(), "cpu")
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())


def test_metrics_of_a_model_that_always_answers_the_same():
    labels = np.array([0, 1, 1, 2, 3])
    probabilities = np.tile([0.1, 0.7, 0.1, 0.1], (5, 1))
    metrics = compute_metrics(labels, probabilities)
    assert metrics["accuracy"] == pytest.approx(0.4)
    assert metrics["macro_f1"] == pytest.approx((2 * 0.4 / 1.4) / 4)
    assert metrics["per_category"]["ACR5"]["recall"] == 0
    assert metrics["confusion_matrix"][0] == [0, 1, 0, 0]


def test_average_per_breast():
    images = pd.DataFrame({"breast_id": ["a", "b", "a"]})
    probabilities = np.array([[0.8, 0.2, 0, 0], [0, 0, 0, 1.0], [0.4, 0.6, 0, 0]])
    labels, averages = average_per_breast(images, np.array([0, 3, 0]), probabilities)
    assert labels.tolist() == [0, 3]
    assert averages[0] == pytest.approx([0.6, 0.4, 0, 0])
