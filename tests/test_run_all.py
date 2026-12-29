import json

from src.training.run_all import choose_backbone, write_configs


def test_best_average_is_chosen():
    results = {
        "a": {"validation_macro_f1": {"per_image": [0.9, 0.1], "per_breast": [1, 1]}},
        "b": {"validation_macro_f1": {"per_image": [0.6, 0.6], "per_breast": [0, 0]}},
    }
    assert choose_backbone(results) == "b"


def test_fine_tuning_is_the_only_difference(tmp_path):
    (tmp_path / "cnn.json").write_text(json.dumps({"name": "cnn", "dropout": 0.3, "seed": 42}))
    write_configs("resnet18", tmp_path)
    transfer = json.loads((tmp_path / "transfer.json").read_text())
    fine_tuning = json.loads((tmp_path / "fine_tuning.json").read_text())
    changed = {key for key in fine_tuning if fine_tuning[key] != transfer.get(key)}
    assert changed == {"name", "fine_tune", "fine_tune_learning_rate"}
    assert transfer["seed"] == 42
