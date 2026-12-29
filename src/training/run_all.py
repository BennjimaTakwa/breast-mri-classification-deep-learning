"""Train every round that has no result yet, for the three approaches.

It can be stopped and started again: the finished rounds are skipped.

Usage: python -m src.training.run_all D:/breast-mri-data
"""

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from src.data.split import N_FOLDS

APPROACHES = ["cnn", "transfer", "fine_tuning"]
BACKBONES_FILE = Path("results/backbones.json")


def keep_awake() -> None:
    """Ask Windows not to sleep while this program is running."""
    if sys.platform == "win32":
        system_required, continuous = 0x00000001, 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required)


def choose_backbone(results: dict) -> str:
    """The network with the best average validation macro-F1 per image."""
    averages = {
        name: np.mean(values["validation_macro_f1"]["per_image"])
        for name, values in results.items()
    }
    return max(averages, key=averages.get)


def write_configs(backbone: str, folder: Path = Path("configs")) -> None:
    """Same settings as the CNN. The third approach only adds the fine-tuning."""
    cnn = json.loads((folder / "cnn.json").read_text())
    transfer = {**cnn, "name": "transfer", "backbone": backbone}
    fine_tuning = {
        **transfer,
        "name": "fine_tuning",
        "fine_tune": True,
        "fine_tune_learning_rate": 0.0001,
    }
    for config in (transfer, fine_tuning):
        (folder / f"{config['name']}.json").write_text(json.dumps(config, indent=2) + "\n")


def run(module: str, *arguments: str) -> None:
    subprocess.run([sys.executable, "-m", module, *arguments], check=True)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.training.run_all <dataset folder>")

    data_dir = sys.argv[1]
    keep_awake()
    if not BACKBONES_FILE.exists():
        run("src.training.compare_backbones", data_dir)
    backbone = choose_backbone(json.loads(BACKBONES_FILE.read_text()))
    write_configs(backbone)
    print(f"Pretrained network: {backbone}", flush=True)

    for name in APPROACHES:
        for number in range(1, N_FOLDS + 1):
            if Path(f"results/{name}/round_{number}.json").exists():
                continue
            print(f"\n[{time.strftime('%H:%M')}] {name}, round {number}", flush=True)
            run("src.training.train", f"configs/{name}.json", data_dir, "--round", str(number))
    print("\nAll the rounds are finished.", flush=True)


if __name__ == "__main__":
    main()
