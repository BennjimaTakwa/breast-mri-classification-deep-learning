# Breast MRI Classification with Deep Learning

Semester project: classify breast MRI images into four ACR categories
(ACR2, ACR3, ACR4, ACR5).

> This is an academic research prototype and is not intended for medical diagnosis.

## Plan

- [x] Project setup
- [ ] Dataset exploration
- [ ] Preprocessing and patient-level split
- [ ] CNN trained from scratch
- [ ] Transfer learning
- [ ] Optimization experiment
- [ ] Final evaluation and comparison
- [ ] Grad-CAM
- [ ] Demo application
- [ ] Report

## Setup

Requires Python 3.13. The pinned PyTorch build uses CUDA 12.6, so an NVIDIA GPU
with a recent driver is recommended. It also runs on CPU, only slower.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Check the installation:

```powershell
python -m src.utils.check_environment
python -m pytest
```

## Data

The MRI images are not included in this repository and must not be added to it.
They are stored in a separate folder outside the project.
