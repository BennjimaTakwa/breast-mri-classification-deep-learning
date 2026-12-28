"""Split the patients into five folds for cross-validation.

In each round, one fold is the test set, the next one is the validation set and
the other three are the training set. Every patient is tested exactly once.

Usage: python -m src.data.split D:/breast-mri-data
"""

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.index import build_index

N_FOLDS = 5
FOLDS_FILE = Path("configs/folds.json")


def make_folds(index: pd.DataFrame, seed: int = 42) -> list[list[int]]:
    """Return the patient numbers of each fold."""
    # One row per breast: a breast with 500 images must not count more than another
    breasts = index.drop_duplicates("breast_id")
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    parts = splitter.split(breasts, y=breasts["acr"], groups=breasts["patient_id"])
    return [
        sorted(int(patient) for patient in breasts.iloc[rows]["patient_id"].unique())
        for _, rows in parts
    ]


def load_folds(path: str | Path = FOLDS_FILE) -> list[list[int]]:
    return json.loads(Path(path).read_text())["folds"]


def check_no_leakage(sets: dict[str, pd.DataFrame]) -> None:
    """Stop with an error if a patient is in more than one set."""
    names = list(sets)
    for position, first in enumerate(names):
        for second in names[position + 1 :]:
            shared = set(sets[first]["patient_id"]) & set(sets[second]["patient_id"])
            if shared:
                raise ValueError(f"Data leakage: patients {sorted(shared)} in {first} and {second}")


def split_index(
    index: pd.DataFrame, folds: list[list[int]], test_fold: int
) -> dict[str, pd.DataFrame]:
    """Return the training, validation and test images of one round."""
    fold_of_patient = {patient: fold for fold, patients in enumerate(folds) for patient in patients}
    fold = index["patient_id"].map(fold_of_patient)
    if fold.isna().any():
        missing = sorted(index.loc[fold.isna(), "patient_id"].unique().tolist())
        raise ValueError(f"Patients without a fold: {missing}")

    val_fold = (test_fold + 1) % len(folds)
    sets = {
        "train": index[~fold.isin([test_fold, val_fold])],
        "val": index[fold == val_fold],
        "test": index[fold == test_fold],
    }
    check_no_leakage(sets)
    return sets


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.data.split <dataset folder>")

    index, _ = build_index(sys.argv[1])
    folds = make_folds(index)
    FOLDS_FILE.parent.mkdir(exist_ok=True)
    lines = ",\n".join(f"    {json.dumps(patients)}" for patients in folds)
    FOLDS_FILE.write_text(f'{{\n  "folds": [\n{lines}\n  ]\n}}\n')
    print(f"Saved {FOLDS_FILE.as_posix()}\n")

    print("Round  Set    Patients  Images  Breasts in ACR2/3/4/5")
    for test_fold in range(N_FOLDS):
        for name, images in split_index(index, folds, test_fold).items():
            breasts = images.drop_duplicates("breast_id")["acr"].value_counts()
            counts = "/".join(str(breasts.get(acr, 0)) for acr in [2, 3, 4, 5])
            patients = images["patient_id"].nunique()
            print(f"{test_fold + 1:<6} {name:<6} {patients:<9} {len(images):<7} {counts}")
    print("\nNo patient is shared between the sets.")


if __name__ == "__main__":
    main()
