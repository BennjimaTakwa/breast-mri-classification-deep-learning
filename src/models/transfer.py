"""Models that start from filters already learned on ImageNet photos."""

import torch
from torch import nn
from torchvision import models


def resnet18(weights):
    model = models.resnet18(weights=weights)
    n_features = model.fc.in_features
    model.fc = nn.Identity()
    return model, n_features, [model.layer4]


def densenet121(weights):
    model = models.densenet121(weights=weights)
    n_features = model.classifier.in_features
    model.classifier = nn.Identity()
    return model, n_features, [model.features.denseblock4, model.features.norm5]


def efficientnet_b0(weights):
    model = models.efficientnet_b0(weights=weights)
    n_features = model.classifier[1].in_features
    model.classifier = nn.Identity()
    return model, n_features, list(model.features[7:])


BACKBONES = {
    "resnet18": resnet18,
    "densenet121": densenet121,
    "efficientnet_b0": efficientnet_b0,
}


class TransferModel(nn.Module):
    """A pretrained network whose last layer is replaced by four ACR scores.

    With fine_tune=False, only the new layer learns.
    With fine_tune=True, the last block of the pretrained network learns too.
    """

    def __init__(
        self,
        backbone: str,
        n_classes: int = 4,
        dropout: float = 0.3,
        fine_tune: bool = False,
        pretrained: bool = True,
    ):
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained else None
        # A plain list, so that PyTorch does not save these layers twice
        self.backbone, n_features, self.last_layers = BACKBONES[backbone](weights)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_features, n_classes))
        self.fine_tune = fine_tune

        self.backbone.requires_grad_(False)
        if fine_tune:
            for layer in self.last_layers:
                layer.requires_grad_(True)

    def train(self, mode: bool = True):
        """Keep the frozen layers in evaluation mode, so their statistics do not change."""
        super().train(mode)
        self.backbone.eval()
        if self.fine_tune:
            for layer in self.last_layers:
                layer.train(mode)
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # The pretrained networks expect three colour channels
        return self.classifier(self.backbone(images.repeat(1, 3, 1, 1)))
