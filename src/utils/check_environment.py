"""Check that PyTorch works and can train on the GPU.

Usage: python -m src.utils.check_environment
"""

import platform

import torch
import torchvision
from torch import nn


def main() -> None:
    print(f"Python       {platform.python_version()}")
    print(f"PyTorch      {torch.__version__}")
    print(f"Torchvision  {torchvision.__version__}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu = torch.cuda.get_device_properties(device)
        print(f"GPU          {gpu.name} ({gpu.total_memory / 1024**3:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("GPU          not available, training will run on the CPU")

    # One forward and backward pass on random images: batch, channels, height, width
    images = torch.randn(4, 1, 224, 224, device=device)
    conv = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1).to(device)
    output = conv(images)
    output.mean().backward()

    print(f"Test pass    {tuple(images.shape)} -> {tuple(output.shape)} on {device}")


if __name__ == "__main__":
    main()
