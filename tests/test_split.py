import pandas as pd
import pytest

from src.data.split import check_no_leakage, load_folds, make_folds, split_index


@pytest.fixture
def index():
    """25 patients with two breasts each and a different number of images."""
    rows = []
    for patient in range(1, 26):
        for acr in (2 + patient % 2, 4 + patient % 2):
            for image in range(1 + patient % 7):
                rows.append((f"{acr}_{patient}_{image}.jpg", acr, patient, f"ACR{acr}_{patient}"))
    return pd.DataFrame(rows, columns=["path", "acr", "patient_id", "breast_id"])


def test_no_patient_is_shared(index):
    folds = make_folds(index)
    for test_fold in range(5):
        sets = split_index(index, folds, test_fold)
        train, val, test = (set(sets[name]["patient_id"]) for name in ("train", "val", "test"))
        assert not train & val
        assert not train & test
        assert not val & test


def test_every_image_is_used_once_per_round(index):
    folds = make_folds(index)
    for test_fold in range(5):
        sets = split_index(index, folds, test_fold)
        paths = pd.concat(sets.values())["path"]
        assert sorted(paths) == sorted(index["path"])


def test_every_patient_is_tested_once(index):
    folds = make_folds(index)
    tested = [p for k in range(5) for p in split_index(index, folds, k)["test"]["patient_id"].unique()]
    assert sorted(tested) == list(range(1, 26))


def test_same_seed_gives_same_folds(index):
    assert make_folds(index, seed=42) == make_folds(index, seed=42)
    assert make_folds(index, seed=42) != make_folds(index, seed=7)


def test_leakage_is_detected():
    train = pd.DataFrame({"patient_id": [1, 2]})
    test = pd.DataFrame({"patient_id": [2, 3]})
    with pytest.raises(ValueError, match=r"patients \[2\] in train and test"):
        check_no_leakage({"train": train, "test": test})


def test_unknown_patient_is_an_error(index):
    folds = make_folds(index)
    folds[0].pop()
    with pytest.raises(ValueError, match="without a fold"):
        split_index(index, folds, test_fold=0)


def test_saved_folds_contain_each_patient_once():
    patients = [patient for fold in load_folds() for patient in fold]
    assert len(patients) == len(set(patients)) == 35
    assert 72 not in patients  # merged with patient 7
