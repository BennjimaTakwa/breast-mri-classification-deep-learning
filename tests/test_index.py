import pytest

from src.data.index import build_index, parse_filename


def test_parse_valid_filename():
    assert parse_filename("ACR3_12_W7_36.jpg") == {
        "acr": 3,
        "patient_id": 12,
        "breast_id": "ACR3_12",
        "phase": 7,
        "image_index": 36,
    }


def test_side_letter_separates_breasts_but_not_patients():
    right = parse_filename("ACR3_10d_W0_1.jpg")
    left = parse_filename("ACR3_10g_W0_1.jpg")
    assert right["patient_id"] == left["patient_id"] == 10
    assert right["breast_id"] != left["breast_id"]


def test_patient_72_is_merged_with_patient_7():
    first = parse_filename("ACR3_7_W0_1.jpg")
    second = parse_filename("ACR3_72_W0_1.jpg")
    assert first["patient_id"] == second["patient_id"]
    assert first["breast_id"] != second["breast_id"]


def test_leading_zeros_give_the_same_patient():
    first = parse_filename("ACR2_012_W0_1.jpg")
    second = parse_filename("ACR4_12_W0_1.jpg")
    assert first["patient_id"] == second["patient_id"]


@pytest.mark.parametrize(
    "name",
    ["ACR1_12_W0_1.jpg", "ACR3_12_W8_1.jpg", "ACR3_W0_1.jpg", "ACR3_12x_W0_1.jpg", "ACR3_12_W0_1.txt", "scan.jpg"],
)
def test_other_names_are_rejected(name):
    assert parse_filename(name) is None


def test_build_index(tmp_path):
    for name in ["ACR2/ACR2_5_W0_1.jpg", "ACR4/ACR4_5_W0_1.jpg", "ACR4/ACR4_8_W1_2.JPG", "notes.txt"]:
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.touch()

    index, unrecognized = build_index(tmp_path)

    assert len(index) == 3
    assert index["patient_id"].nunique() == 2  # patient 5 is in ACR2 and ACR4
    assert unrecognized == ["notes.txt"]


def test_missing_folder_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset folder not found"):
        build_index(tmp_path / "missing")
