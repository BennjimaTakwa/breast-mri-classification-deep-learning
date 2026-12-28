import numpy as np
import pytest
from PIL import Image

from src.data.checks import compare_halves, measure_images
from src.data.index import build_index


@pytest.fixture
def dataset(tmp_path):
    """Two patients with smooth random images, cut in two like the real ones."""
    rng = np.random.default_rng(0)
    for patient, categories in {1: (2, 4), 2: (3, 5)}.items():
        for image_index in range(1, 6):
            small = Image.fromarray(rng.integers(0, 256, (12, 16), dtype=np.uint8))
            pixels = np.asarray(small.resize((453, 311), Image.Resampling.BICUBIC))
            for acr, half in zip(categories, (pixels[:, :227], pixels[:, 227:])):
                name = f"ACR{acr}_{patient}_W0_{image_index}.jpg"
                Image.fromarray(half).save(tmp_path / name, quality=95)
    return tmp_path


def test_measure_images(dataset):
    index, _ = build_index(dataset)
    measures = measure_images(index, dataset)
    assert len(measures) == 20
    assert set(measures["width"]) == {226, 227}
    assert measures["file_hash"].is_unique


def test_halves_of_the_same_patient_match(dataset):
    index, _ = build_index(dataset)
    pairs = compare_halves(index, dataset, min_images=5)
    assert len(pairs) == 4
    assert pairs.loc[pairs["same_patient"], "similarity"].min() > 0.95
    assert pairs.loc[~pairs["same_patient"], "similarity"].max() < 0.9
