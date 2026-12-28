import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.models.cnn import SmallCNN

APP = str(Path("app/streamlit_app.py").resolve())


@pytest.fixture
def trained_model(monkeypatch):
    """Replace the trained model by a new one, so the test needs no file."""
    model = SmallCNN().eval()
    saved = {"mean": 0.1, "std": 0.15}
    monkeypatch.setattr("src.evaluation.evaluate.load_model", lambda file: (model, saved))
    monkeypatch.setattr(Path, "exists", lambda self: True)


def test_disclaimer_is_always_visible(trained_model):
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert "not intended for medical diagnosis" in app.warning[0].value


def test_prediction(trained_model):
    torch.manual_seed(0)
    file = io.BytesIO()
    pixels = np.random.default_rng(0).integers(0, 255, (311, 226), dtype=np.uint8)
    Image.fromarray(pixels).save(file, format="PNG")
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.file_uploader[0].upload("breast.png", file.getvalue(), "image/png").run()
    assert not app.exception
    assert app.metric[0].value in ["ACR2", "ACR3", "ACR4", "ACR5"]
    assert "not intended for medical diagnosis" in app.warning[0].value


def test_invalid_file(trained_model):
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.file_uploader[0].upload("breast.png", b"not an image", "image/png").run()
    assert not app.exception
    assert app.error[0].value == "This file is not a valid image."
