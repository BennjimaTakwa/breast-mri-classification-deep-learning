"""List the dataset images and read the information stored in their filenames.

Filename format: ACR{category}_{patient}{side}_W{phase}_{image}.jpg
The side (d or g) is only written when both breasts have the same category.

Usage: python -m src.data.index D:/breast-mri-data
"""

import re
import sys
from pathlib import Path

import pandas as pd

FILENAME = re.compile(r"(ACR([2-5])_(\d+)[dg]?)_W([0-7])_(\d+)\.jpe?g", re.IGNORECASE)
COLUMNS = ["path", "acr", "patient_id", "breast_id", "phase", "image_index"]

# Patient 72 is the second breast of patient 7: the two halves of the original
# images match along the cut. Keeping both numbers would leak data.
SAME_PATIENT = {72: 7}


def parse_filename(name: str) -> dict | None:
    """Return the fields of a filename, or None if it does not follow the format."""
    match = FILENAME.fullmatch(name)
    if match is None:
        return None

    # Integers, so that "072" and "72" are treated as the same patient
    acr, patient_id, phase, image_index = map(int, match.group(2, 3, 4, 5))
    return {
        "acr": acr,
        "patient_id": SAME_PATIENT.get(patient_id, patient_id),
        "breast_id": match.group(1),
        "phase": phase,
        "image_index": image_index,
    }


def build_index(data_dir: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Return one row per image, and the files whose name was not recognized."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")

    rows, unrecognized = [], []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        relative_path = path.relative_to(data_dir).as_posix()
        fields = parse_filename(path.name)
        if fields is None:
            unrecognized.append(relative_path)
        else:
            rows.append({"path": relative_path, **fields})

    return pd.DataFrame(rows, columns=COLUMNS), unrecognized


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.data.index <dataset folder>")

    index, unrecognized = build_index(sys.argv[1])
    print(f"Images              {len(index)}")
    print(f"Patients            {index['patient_id'].nunique()}")
    print(f"Breasts             {index['breast_id'].nunique()}")
    print(f"Unrecognized files  {len(unrecognized)}")
    for name in unrecognized[:5]:
        print(f"  {name}")

    per_class = index.groupby("acr").agg(
        images=("path", "size"),
        breasts=("breast_id", "nunique"),
        patients=("patient_id", "nunique"),
    )
    print(f"\n{per_class}")

    classes_per_patient = index.groupby("patient_id")["acr"].nunique()
    print(f"\nPatients in several ACR categories: {(classes_per_patient > 1).sum()}")


if __name__ == "__main__":
    main()
