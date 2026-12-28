"""Measure the images and look for breasts that belong to the same patient."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def measure_images(index: pd.DataFrame, data_dir: str | Path) -> pd.DataFrame:
    """Add the size, colour mode, brightness and file hash of every image."""

    def measure(relative_path: str) -> dict:
        path = Path(data_dir) / relative_path
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("L"))
            return {
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
                "mean_intensity": pixels.mean(),
                "dark_share": (pixels < 10).mean(),
                "file_hash": hashlib.sha256(path.read_bytes()).hexdigest(),
            }

    with ThreadPoolExecutor() as pool:
        measures = list(pool.map(measure, index["path"]))
    return index.join(pd.DataFrame(measures, index=index.index))


def compare_halves(
    index: pd.DataFrame, data_dir: str | Path, min_images: int = 20
) -> pd.DataFrame:
    """Compare the breasts along the line where the original images were cut.

    The professor cut each image in two: the first half is 227 pixels wide and the
    second 226. If two halves come from the same image, the last column of the first
    one and the first column of the second one are almost identical.
    """

    def read_edge(row) -> tuple:
        with Image.open(Path(data_dir) / row.path) as image:
            pixels = np.asarray(image.convert("L"), dtype=np.float32)
        is_first_half = pixels.shape[1] == 227
        edge = pixels[:, -1] if is_first_half else pixels[:, 0]
        edge = edge - edge.mean()
        return is_first_half, row, edge / (np.linalg.norm(edge) + 1e-6)

    with ThreadPoolExecutor() as pool:
        edges = list(pool.map(read_edge, index.itertuples()))

    first_halves, second_halves, patient = {}, {}, {}
    for is_first_half, row, edge in edges:
        halves = first_halves if is_first_half else second_halves
        halves.setdefault(row.breast_id, {})[row.phase, row.image_index] = edge
        patient[row.breast_id] = row.patient_id

    rows = []
    for first, first_edges in first_halves.items():
        for second, second_edges in second_halves.items():
            shared = first_edges.keys() & second_edges.keys()
            if len(shared) < min_images:
                continue
            # Correlation of the two edges, for each pair of matching images
            scores = [first_edges[key] @ second_edges[key] for key in shared]
            rows.append(
                {
                    "first_half": first,
                    "second_half": second,
                    "same_patient": patient[first] == patient[second],
                    "similarity": float(np.median(scores)),
                }
            )
    return pd.DataFrame(rows)
