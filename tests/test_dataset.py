import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.data.dataset import make_datasets, make_loaders
from src.data.preprocessing import compute_mean_std, prepare_image


def test_prepare_image_keeps_proportions():
    white = Image.new("L", (226, 311), color=255)
    pixels = prepare_image(white)
    assert pixels.shape == (224, 224)
    assert (pixels[:, :25] == 0).all()  # black border on the left
    assert (pixels[:, -25:] == 0).all()  # and on the right
    visible_width = (pixels[112] > 127).sum()
    assert abs(visible_width - 224 * 226 / 311) <= 2


def test_prepare_image_accepts_colour_images():
    assert prepare_image(Image.new("RGB", (400, 300))).shape == (224, 224)


def test_mean_std():
    pixels = torch.randint(0, 256, (10, 1, 20, 20), dtype=torch.uint8)
    mean, std = compute_mean_std(pixels)
    expected = pixels.numpy() / 255
    assert mean == pytest.approx(expected.mean())
    assert std == pytest.approx(expected.std())


@pytest.fixture
def sets(tmp_path):
    """Dark training images, bright validation and test images."""
    rng = np.random.default_rng(0)
    result = {}
    for name, low, high in [("train", 0, 100), ("val", 150, 256), ("test", 150, 256)]:
        rows = []
        for acr in [2, 3, 4, 5]:
            small = Image.fromarray(rng.integers(low, high, (8, 6), dtype=np.uint8))
            small.resize((226, 311)).save(tmp_path / f"{name}_{acr}.jpg")
            rows.append({"path": f"{name}_{acr}.jpg", "acr": acr})
        result[name] = pd.DataFrame(rows)
    return result, tmp_path


def test_statistics_come_from_training_images_only(sets):
    frames, folder = sets
    datasets = make_datasets(frames, folder)
    mean, std = compute_mean_std(datasets["train"].pixels)
    for dataset in datasets.values():
        assert (dataset.mean, dataset.std) == (mean, std)


def test_items(sets):
    frames, folder = sets
    datasets = make_datasets(frames, folder)
    image, label = datasets["test"][3]
    assert image.shape == (1, 224, 224)
    assert image.dtype == torch.float32
    assert label == 3  # ACR5


def test_only_training_images_change(sets):
    frames, folder = sets
    datasets = make_datasets(frames, folder)
    torch.manual_seed(0)
    assert not torch.equal(datasets["train"][0][0], datasets["train"][0][0])
    assert torch.equal(datasets["val"][0][0], datasets["val"][0][0])
    assert torch.equal(datasets["test"][0][0], datasets["test"][0][0])


def test_loaders(sets):
    frames, folder = sets
    loaders = make_loaders(make_datasets(frames, folder), batch_size=4)
    images, labels = next(iter(loaders["test"]))
    assert images.shape == (4, 1, 224, 224)
    assert labels.tolist() == [0, 1, 2, 3]  # not shuffled
