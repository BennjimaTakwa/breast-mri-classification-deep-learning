# Breast MRI Classification with Deep Learning

Semester project: classify breast MRI images into four ACR categories
(ACR2, ACR3, ACR4, ACR5).

> This is an academic research prototype and is not intended for medical diagnosis.

## Plan

- [x] Project setup
- [x] Dataset exploration
- [x] Patient-level split
- [x] Preprocessing
- [x] CNN trained from scratch
- [x] Transfer learning
- [x] Optimization experiment
- [x] Final evaluation and comparison
- [x] Grad-CAM
- [x] Demo application
- [x] Report

## Main result

The dataset has 12,494 images but only 35 patients. **On patients they have never seen, none of the three
models is significantly better than chance.** The final model must not be used to classify a breast MRI.

| Final model (transfer learning), test patients | Macro-F1 | 95% interval | Chance |
|---|---|---|---|
| Per image | 0.261 | 0.203 to 0.315 | 0.249 |
| Per breast | 0.281 | 0.177 to 0.388 | 0.234 |

Read more:

- [Technical report](docs/report.md), also as a [PDF](docs/report.pdf)
- [Comparison of the three approaches](notebooks/03_comparison.ipynb)
- [Literature review](docs/literature_review.md)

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

Each image shows one breast. Its filename follows this format:

`ACR{category}_{patient}{side}_W{phase}_{image}.jpg`

| Part | Meaning |
|---|---|
| `category` | ACR category of the breast, from 2 to 5 |
| `patient` | Anonymized patient identifier |
| `side` | `d` (right) or `g` (left), only when both breasts have the same category |
| `phase` | Phase of the dynamic acquisition, from 0 to 7 |
| `image` | Image index after preprocessing |

The category describes the whole breast, so the lesion is not visible on every image.
The same patient can appear in several categories, so the data is split by patient.

List the images and count them by category:

```powershell
python -m src.data.index D:/breast-mri-data
```

The exploration is in `notebooks/01_exploration.ipynb`. It only contains counts and charts.
To look at example images before and after preprocessing, save two figures in `outputs/`,
which Git ignores:

```powershell
python -m src.data.samples D:/breast-mri-data
```

## Patient-level split

The dataset has only 35 patients, so the models are evaluated with 5-fold cross-validation.
In each round, one fold is used for the test, one for validation and three for training.
All the images of a patient stay in the same fold.

The folds are saved in `configs/folds.json`. To create them again:

```powershell
python -m src.data.split D:/breast-mri-data
```

## Preprocessing

1. Add black borders to make the image square, so the breast is not stretched.
2. Resize to 224 x 224 pixels.
3. Training images only: random flip, small rotation, shift, zoom and brightness change.
4. Normalize with the mean and standard deviation of the training images.

## Training

Train the CNN on one round, from 1 to 5:

```powershell
python -m src.training.train configs/cnn.json D:/breast-mri-data --round 1
```

Train all the rounds of the three approaches (about five hours on an RTX 2050):

```powershell
python -m src.training.run_all D:/breast-mri-data
```

The settings are in `configs/`, the scores are saved in `results/` and the trained models in
`outputs/`, which Git ignores. Only the training and validation patients are used at this stage.

## Evaluation rules

These rules were written before looking at any test result.

1. Every choice (network, settings, number of epochs) uses the validation patients only.
2. The final model is the one with the best average validation macro-F1 per image over the five
   rounds.
3. The test patients are used once, for the three approaches, after all the choices are made:
   `python -m src.evaluation.evaluate cnn D:/breast-mri-data`.
4. Results are given per image and per breast, with a 95% interval obtained by drawing the
   patients again.

**Final model: transfer learning**, chosen with rule 2 before the test.

| Approach | Validation macro-F1 per image | Per breast |
|---|---|---|
| CNN from scratch | 0.293 ± 0.060 | 0.278 ± 0.071 |
| **Transfer learning** | **0.314 ± 0.075** | **0.321 ± 0.180** |
| Fine-tuning | 0.273 ± 0.039 | 0.274 ± 0.067 |

## Explanations and report charts

These commands use the predictions saved by the final test:

```powershell
python -m src.evaluation.errors transfer
python -m src.explainability.examples transfer D:/breast-mri-data
python -m src.evaluation.figures
```

The Grad-CAM figure contains medical images, so it is saved in `outputs/`. A heatmap shows where the model
looked. It does not show the position of a lesion.

## Demo application

```powershell
streamlit run app/streamlit_app.py
```

The application needs the trained model in `outputs/`, so train it first. It shows the predicted category, the score of each category and a Grad-CAM heatmap.
It uses the trained model chosen in `configs/app.json` and only runs on the local computer.
