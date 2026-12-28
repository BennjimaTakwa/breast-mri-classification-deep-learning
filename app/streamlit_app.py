"""Demo application: predict the ACR category of a breast MRI image.

Usage: streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.preprocessing import prepare_image  # noqa: E402
from src.evaluation.evaluate import load_model  # noqa: E402
from src.evaluation.metrics import NAMES  # noqa: E402
from src.explainability.gradcam import grad_cam  # noqa: E402

DISCLAIMER = (
    "This application is an academic research prototype and is not intended for medical diagnosis."
)


@st.cache_resource
def get_model():
    """Load the trained model once. Nothing is trained here."""
    choice = json.loads((ROOT / "configs" / "app.json").read_text())
    file = ROOT / "outputs" / choice["model"] / f"round_{choice['round']}.pt"
    return load_model(file) if file.exists() else (None, file)


def add_heatmap(pixels: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    """Put the heatmap over the image. Weak areas stay transparent."""
    gray = np.repeat(pixels[..., None] / 255, 3, axis=2)
    colors = matplotlib.colormaps["inferno"](heatmap)[..., :3]
    opacity = 0.6 * heatmap[..., None]
    return (1 - opacity) * gray + opacity * colors


def main() -> None:
    st.set_page_config(page_title="Breast MRI classification", layout="wide")
    st.title("Breast MRI classification")
    st.warning(DISCLAIMER)

    model, saved = get_model()
    if model is None:
        st.error(f"Trained model not found: {saved.relative_to(ROOT)}. Train it first (see README).")
        return

    file = st.file_uploader("MRI image of one breast", type=["jpg", "jpeg", "png"])
    st.caption("The image is processed on this computer and is not saved.")
    if file is None:
        return

    try:
        image = Image.open(file)
        pixels = prepare_image(image)
    except (UnidentifiedImageError, OSError):
        st.error("This file is not a valid image.")
        return

    # Same preparation as the training images
    normalized = (torch.from_numpy(pixels.copy()).float() / 255 - saved["mean"]) / saved["std"]
    explained = st.selectbox("Explain the score of", ["Predicted category", *NAMES])
    category = None if explained == "Predicted category" else NAMES.index(explained)
    heatmap, probabilities = grad_cam(model, normalized.unsqueeze(0), category)

    left, middle, right = st.columns(3)
    with left:
        st.subheader("Image")
        st.image(pixels, width="stretch")
    with middle:
        st.subheader("Grad-CAM")
        st.image(add_heatmap(pixels, heatmap), clamp=True, width="stretch")
        st.caption(
            "Bright areas increased the score. They show where the model looked, "
            "not the position of a lesion."
        )
    with right:
        st.subheader("Prediction")
        st.metric("Most probable category", NAMES[int(probabilities.argmax())])
        for name, probability in zip(NAMES, probabilities):
            st.progress(float(probability), text=f"{name}: {probability:.1%}")
        st.caption(
            "The scores of the model are not reliable probabilities. "
            "The model always answers, even for an image that is not a breast MRI."
        )

    with st.expander("Scores as a table"):
        st.dataframe(pd.DataFrame({"Category": NAMES, "Score": probabilities.round(3)}), hide_index=True)


main()
