import pytest
import torch

from src.models.build import build_model, build_optimizer
from src.models.transfer import BACKBONES, TransferModel


def make_config(**changes):
    config = {
        "backbone": "resnet18",
        "dropout": 0.3,
        "learning_rate": 0.001,
        "fine_tune_learning_rate": 0.0001,
        "weight_decay": 0.0001,
    }
    return config | changes


def one_step(model, optimizer):
    """Train on one batch and return the names of the values that changed."""
    before = {name: value.clone() for name, value in model.state_dict().items()}
    model.train()
    model(torch.randn(4, 1, 64, 64)).square().mean().backward()
    optimizer.step()
    return {name for name, value in model.state_dict().items() if not torch.equal(before[name], value)}


@pytest.mark.parametrize("backbone", BACKBONES)
def test_one_score_per_category(backbone):
    model = TransferModel(backbone, pretrained=False).eval()
    assert model(torch.randn(2, 1, 64, 64)).shape == (2, 4)


def test_frozen_model_only_changes_the_new_layer():
    config = make_config()
    model = build_model(config, pretrained=False)
    changed = one_step(model, build_optimizer(model, config))
    assert changed == {"classifier.1.weight", "classifier.1.bias"}


@pytest.mark.parametrize("backbone", BACKBONES)
def test_fine_tuning_changes_the_last_block_only(backbone):
    config = make_config(backbone=backbone, fine_tune=True)
    model = build_model(config, pretrained=False)
    last_block = {id(p) for layer in model.last_layers for p in layer.parameters()}
    first_layers = [p for p in model.backbone.parameters() if id(p) not in last_block]
    before = [p.clone() for p in first_layers]
    changed = one_step(model, build_optimizer(model, config))
    assert any(name.startswith("backbone.") for name in changed)
    assert all(torch.equal(a, b) for a, b in zip(before, first_layers))


def test_pretrained_layers_have_a_smaller_learning_rate():
    config = make_config(fine_tune=True)
    model = build_model(config, pretrained=False)
    new, pretrained = build_optimizer(model, config).param_groups
    assert (new["lr"], pretrained["lr"]) == (0.001, 0.0001)
    assert len(new["params"]) == 2
    assert len(pretrained["params"]) == len(list(model.backbone.layer4.parameters()))


def test_weights_are_saved_once():
    names = build_model(make_config(), pretrained=False).state_dict()
    assert all(name.startswith(("backbone.", "classifier.")) for name in names)
