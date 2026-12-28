"""Create a model and its optimizer from a configuration."""

import torch
from torch import nn

from src.models.cnn import SmallCNN
from src.models.transfer import TransferModel


def build_model(config: dict, pretrained: bool = True) -> nn.Module:
    """Set pretrained=False when saved weights are loaded just after."""
    if config.get("backbone") is None:
        return SmallCNN(dropout=config["dropout"])
    return TransferModel(
        config["backbone"],
        dropout=config["dropout"],
        fine_tune=config.get("fine_tune", False),
        pretrained=pretrained,
    )


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """Adam on the layers that learn. The pretrained ones change more slowly."""
    groups = [{"params": [], "lr": config["learning_rate"]}]
    if config.get("fine_tune"):
        groups.append({"params": [], "lr": config["fine_tune_learning_rate"]})

    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            is_pretrained = name.startswith("backbone.")
            groups[1 if is_pretrained else 0]["params"].append(parameter)
    return torch.optim.Adam(groups, weight_decay=config["weight_decay"])
