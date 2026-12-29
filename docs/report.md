# Automatic Classification of Breast MRI Images Using Deep Learning

Technical report of the semester project.

> This is an academic research prototype and is not intended for medical diagnosis.

## Summary

This project trains and compares three deep learning models that predict the ACR category (ACR2 to ACR5) of a breast
from MRI images. The dataset has 12,494 images, but only 35 patients. The models are evaluated on patients they have
never seen, with a 5-fold cross-validation by patient.

**Main result: none of the models is significantly better than chance on new patients.** The final model (transfer
learning with EfficientNet-B0) reaches a macro-F1 of 0.261 per image (95% interval 0.203 to 0.315) and 0.281 per breast
(0.177 to 0.388). Chance alone gives about 0.249 and 0.234.

The CNN trained from scratch reached more than 0.96 on its training images. The gap suggests that it recognizes
the patients and not the category. The project therefore delivers a complete and reproducible method, and an honest
negative result, but not a model that can classify breast MRI.

## 1. Problem

Radiologists describe a breast MRI with an ACR category (BI-RADS), which goes from "nothing suspicious"
to "very suspicious". The goal of this project is to predict this category from the images, for four
categories:

| Category | Usual meaning |
|---|---|
| ACR2 | Benign finding |
| ACR3 | Probably benign |
| ACR4 | Suspicious |
| ACR5 | Highly suggestive of malignancy |

Two points make the problem difficult:

- **The reference is the opinion of a radiologist**, not a biopsy. Neighbouring categories overlap.
- **The category describes a whole breast.** Each image shows only a part of it, so many images of an ACR5
  breast may show no lesion at all, and still carry the ACR5 label.

The scientific context is in the [literature review](literature_review.md).

## 2. Dataset

The dataset was provided for the course: 12,494 grayscale JPEG images, made from DICOM files and cut in two
so that each image shows one breast. The filename gives the category, an anonymized patient number, the
phase of the dynamic acquisition (W0 to W7) and the image number.

| Category | Images | Breasts | Patients |
|---|---|---|---|
| ACR2 | 3,574 | 17 | 17 |
| ACR3 | 4,209 | 25 | 19 |
| ACR4 | 2,670 | 12 | 12 |
| ACR5 | 2,041 | 9 | 9 |
| **Total** | **12,494** | **63** | **35** |

The patients cannot be added up, because 22 of the 35 patients appear in two categories (one per breast).

What the [exploration](../notebooks/01_exploration.ipynb) showed:

- **There are only 35 patients.** This is the main limit of the project. The number of images is misleading,
  because the same breast is seen in up to eight phases that are almost identical (median correlation 0.956
  between two phases, against 0.479 between two patients).
- **The categories are unbalanced.** ACR3 has twice as many images as ACR5.
- **The breasts are unbalanced too**, from 56 to 520 images.
- **Patient 72 is patient 7.** Each original image was cut in two, so the two halves match along the cut. The
  halves of 7 and 72 match at 0.997. Known pairs always reach 0.992 and different patients never exceed
  0.938. Both numbers are therefore treated as one patient. This was deduced from the images and has not
  been confirmed by the source of the dataset.
- No unreadable file, no unexpected name and no identical images.

## 3. Method

### 3.1 Split by patient

If two images of a patient are in the training and test sets, the model can recognize the patient instead of
the category. A published study measured a gain of 29 to 55 points of accuracy from this mistake alone
(Yagis et al., 2021).

All the images of a patient, for both breasts and all phases, therefore stay together. With only 35 patients,
a single test set would contain about two ACR5 breasts, which is too few. The project uses
**5-fold cross-validation** instead:

- the patients are divided into five folds, with a similar number of breasts of each category;
- in each round, one fold is the test set, the next one is the validation set and the other three are the
  training set;
- after five rounds, every patient has been tested exactly once, by a model that never saw them.

| Round | Training patients | Validation patients | Test patients | Test breasts (ACR2/3/4/5) |
|---|---|---|---|---|
| 1 | 23 | 6 | 6 | 3/5/2/2 |
| 2 | 22 | 7 | 6 | 3/5/2/2 |
| 3 | 20 | 8 | 7 | 3/5/2/2 |
| 4 | 19 | 8 | 8 | 4/5/3/2 |
| 5 | 21 | 6 | 8 | 4/5/3/1 |

The program stops with an error if a patient is found in two sets.

### 3.2 Preprocessing

1. **Black borders** make the image square, so the breast is not stretched.
2. **Resizing** to 224 × 224 pixels, the size used by the pretrained networks.
3. **Augmentation, training images only:** horizontal flip, rotation up to 10°, shift up to 5%, zoom up to
   5%, and small changes of brightness and contrast. The breasts seen by the model vary a little at each
   epoch, which slows down memorization.
4. **Normalization** with the mean and standard deviation of the training images of the round. Using all the
   images would give the model information about the test set.

### 3.3 Three approaches

| | Approach 1 | Approach 2 | Approach 3 |
|---|---|---|---|
| Name | CNN from scratch | Transfer learning | Fine-tuning |
| Network | 5 convolution blocks | EfficientNet-B0 | EfficientNet-B0 |
| Starting point | Random | ImageNet photos | ImageNet photos |
| Layers that learn | All | New last layer only | New last layer and last block |
| Parameters | 245,620 | 4,012,672 | 4,012,672 |
| Parameters that learn | 245,620 | 5,124 | 1,134,516 |

**Approach 1** is a small network on purpose. Each block looks for local patterns (3 × 3 convolution, batch
normalization, ReLU) and halves the image. An average over the image and one linear layer give the four scores.

**Approach 2** uses a network that already learned to recognize edges, textures and shapes on more than a
million photos. These layers are frozen. Only a new last layer learns to turn their output into four scores.

**Choice of the pretrained network.** ResNet18, DenseNet121 and EfficientNet-B0 were compared on the
validation patients, with a simple classifier on their frozen output:

| Network | Parameters | Validation macro-F1 per image |
|---|---|---|
| ResNet18 | 11,176,512 | 0.261 ± 0.062 |
| DenseNet121 | 6,953,856 | 0.241 ± 0.046 |
| **EfficientNet-B0** | 4,007,548 | **0.277 ± 0.070** |

EfficientNet-B0 had the best average and is the smallest. The differences are smaller than the variation
between rounds, so this does not prove that it is better.

**Approach 3** is the optimization experiment. It changes one thing compared with approach 2: the last block of
the network also learns, ten times more slowly than the new layer (0.0001 instead of 0.001) so that what it
knows is not destroyed. Because everything else is identical, a difference between the two approaches comes
from this change or from the variation of the training itself.

### 3.4 Training

The settings are the same for the three approaches: Adam optimizer, cross-entropy loss, learning rate 0.001,
weight decay 0.0001, dropout 0.3, batches of 32 images, at most 30 epochs. The epoch with the best validation
macro-F1 is kept, and training stops after 8 epochs without improvement.

The imbalance between categories was **not corrected** during training. It is taken into account in the
evaluation, with the macro-F1.

The random numbers are fixed (seed 42). Two rounds of the CNN were interrupted and trained again: all the
epochs already done gave the same scores.

### 3.5 Evaluation

- **Macro-F1** is the main score. It is the average of the F1 of the four categories, so ACR5 counts as much
  as ACR3. A model that always answers ACR3 has an accuracy of 0.337 but a macro-F1 of only 0.126.
- **Per image and per breast.** The scores of all the images of a breast are averaged to give one answer per
  breast, because the ACR category describes the breast.
- **95% interval.** The 35 patients are drawn again at random 1,000 times and the score is computed each time.
  Patients are drawn, not images, because the images of a patient are similar.

These rules were written in the repository before any test result was seen:

1. Every choice uses the validation patients only.
2. The final model is the one with the best average validation macro-F1 per image over the five rounds.
3. The test patients are used once, for the three approaches, after all the choices are made.

## 4. Results

The charts and tables are in the [comparison notebook](../notebooks/03_comparison.ipynb).

### 4.1 Validation and choice of the final model

![Validation macro-F1 of the three approaches](figures/validation_scores.png)

| Approach | Macro-F1 per image | Macro-F1 per breast |
|---|---|---|
| CNN from scratch | 0.293 ± 0.060 | 0.278 ± 0.071 |
| **Transfer learning** | **0.314 ± 0.075** | **0.321 ± 0.180** |
| Fine-tuning | 0.273 ± 0.039 | 0.274 ± 0.067 |
| Always ACR3 | 0.125 | 0.142 |

Average and standard deviation over the five rounds.

**Transfer learning is the final model**, by the rule written in advance. Its lead over the CNN (0.021) is much smaller
than the variation between rounds, so it is not proven to be better.

**The optimization experiment did not help.** Letting the last block learn lowered the average from 0.314 to 0.273.

### 4.2 Overfitting

| Approach | Training macro-F1 | Validation macro-F1 | Gap |
|---|---|---|---|
| CNN from scratch | 0.834 | 0.293 | 0.541 |
| Transfer learning | 0.469 | 0.314 | 0.155 |
| Fine-tuning | 0.693 | 0.273 | 0.420 |

Average at the epoch that was kept. The training score is measured on augmented images, while the model is learning.
In the charts, the dashed line shows the epoch that was kept.

CNN from scratch:

![Learning curves of the CNN](figures/curves_cnn.png)

Transfer learning:

![Learning curves of transfer learning](figures/curves_transfer.png)

Fine-tuning:

![Learning curves of fine-tuning](figures/curves_fine_tuning.png)

The CNN and the fine-tuned network learn their training patients well, without improving on new ones. The frozen network
overfits less because only 5,124 parameters learn, but it stays at about 0.5 even on its training images: filters
learned on photos do not describe these images well enough.

### 4.3 Final test

| | Accuracy | Macro-F1 | 95% interval | Weighted-F1 | Chance | p-value |
|---|---|---|---|---|---|---|
| **Per image** | | | | | | |
| CNN from scratch | 0.252 | 0.237 | 0.135 to 0.323 | 0.242 | 0.244 | 0.54 |
| **Transfer learning** | **0.299** | **0.261** | 0.203 to 0.315 | 0.289 | 0.249 | 0.32 |
| Fine-tuning | 0.252 | 0.242 | 0.137 to 0.337 | 0.248 | 0.241 | 0.47 |
| Always ACR3 | 0.337 | 0.126 | | 0.170 | | |
| **Per breast** | | | | | | |
| CNN from scratch | 0.254 | 0.223 | 0.112 to 0.339 | 0.242 | 0.247 | 0.65 |
| **Transfer learning** | **0.365** | **0.281** | 0.177 to 0.388 | 0.343 | 0.234 | 0.18 |
| Fine-tuning | 0.302 | 0.260 | 0.136 to 0.377 | 0.277 | 0.237 | 0.33 |
| Always ACR3 | 0.397 | 0.142 | | 0.225 | | |

*Chance* is the average macro-F1 when the categories are shuffled between the breasts 5,000 times. The *p-value* is the
share of shuffles that do at least as well as the model. This check was added after the test, to interpret the
result. It did not change any choice.

How to read this table:

- **No p-value is below 0.05.** The results are compatible with chance.
- **The accuracy of the three models is lower than always answering ACR3.** Their macro-F1 is higher only because they
  use the four categories.
- **The test does not separate the three approaches**, because their intervals overlap widely.
- **The final model falls from 0.314 in validation to 0.261 in the test.** The validation patients were used to choose the
  best epoch and the final model, so their scores were too optimistic.

Because the result was so weak, the test was checked separately. The labels match the filenames, every patient was
tested by a model that never saw them, and the reloaded models give their validation scores again, within 0.002.

### 4.4 Scores of each category (final model, per image)

| Category | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| ACR2 | 0.377 | 0.372 | 0.375 | 3,574 |
| ACR3 | 0.323 | 0.415 | 0.363 | 4,209 |
| ACR4 | 0.219 | 0.167 | 0.190 | 2,670 |
| ACR5 | 0.138 | 0.103 | 0.118 | 2,041 |

![Confusion matrices of the final model on the test patients](figures/confusion_final_model.png)

### 4.5 Study of the mistakes (final model)

- **23 of the 63 breasts are recognized.** The model answers ACR3 for 36 of them.
- **6 of the 9 ACR5 breasts are called ACR3**, and only one is recognized. This is the most serious mistake for a
  patient.
- **It does not separate suspicious breasts from the others.** It gives ACR4 or ACR5 to 5 of the 21 suspicious breasts
  (24%) and to 9 of the 42 others (21%).
- **24 of the 40 mistakes are with the next category.** This is mostly because ACR3, its most frequent answer, is next to
  both ACR2 and ACR4.
- **Its scores do not warn about mistakes.** The average score is 0.47 for correct images and 0.50 for wrong ones.
- **No phase stands out clearly:** the accuracy goes from 0.28 (W2) to 0.32 (W6).

## 5. Grad-CAM

Grad-CAM shows which parts of an image increased the score of a category. The program draws correct and wrong
examples next to the original images. This figure contains medical images, so it stays on the computer and is
not in the repository.

A measure was also made on 630 test images, ten per breast. It compares the dark background, including the added borders,
with the heatmap:

| | Value |
|---|---|
| Share of the image that is background | 63% |
| Share of the heatmap on the background | 33% |
| The same, for correct answers | 31% |
| The same, for wrong answers | 34% |

The model looks at the breast more than at the background, but one third of the heatmap is still on areas that contain no
useful information. Correct and wrong answers look almost the same.

**Limits.** The heatmap has only 7 × 7 cells before it is enlarged, so it is not precise. It shows where the model
looked, not where a lesion is. No lesion position is available in the dataset, so this could not be checked. Because the
model is not significantly better than chance, its heatmaps must not be given a medical meaning.

## 6. Demo application

The Streamlit application loads the trained model without training it again. The user chooses an image and sees the
predicted category, the four scores and the heatmap. The page always shows that it is not intended for medical diagnosis
and that the scores are not reliable probabilities. It runs only on the local computer.

It uses the model of round 1. For an honest demonstration, the images must come from the test patients of that round
(8, 10, 14, 19, 24 and 30).

## 7. Discussion

**Why do the models fail on new patients?** The experiments do not prove the cause, but several reasons are likely:

1. **Very few patients.** Each model learns from about 20 patients, with only 5 or 6 ACR5 breasts. Everything that makes
   a patient different (breast shape, density, brightness) can be confused with the category.
2. **Noisy labels.** All the images of a breast carry its category, even when they show no lesion.
3. **Images studied one by one.** Radiologists follow how the contrast enters and leaves the tissue over time. The models do
   not see this information.
4. **A difficult reference.** The category is an opinion, and neighbouring categories overlap.

**Is this result surprising?** Studies with better scores used more patients and often easier problems: 616 women
for two classes (Hu et al., 2020), 153 women for three groups of categories (Xue et al., 2020). A recent model trained on more
than 12,000 exams was still clearly below the radiologists (Brader et al., 2026).

**Why trust a bad score?** A split by image would very probably have given a much higher score, and a false one. The patient-level
split and a single final test are what make this result reliable.

### Limits of this project

- 35 patients from one source, and no test on data from another hospital.
- With 63 breasts, a small real effect would not be visible.
- One random seed. Another seed would give slightly different scores.
- The imbalance between categories was not corrected during training.
- Only one optimization was tested, to keep the number of choices small.
- Patients 7 and 72 were merged from the images, without confirmation from the source.

### What to try next

1. **More patients**, which matters more than any change of network.
2. **One prediction per breast**, with a model that learns which images are important (multiple instance learning).
3. **The dynamic information**, for example the difference between a phase after contrast and the phase before it.
4. **An easier question first:** suspicious (ACR4 and ACR5) or not (ACR2 and ACR3).
5. **Weights in the loss function** to correct the imbalance.
6. **A network pretrained on medical images** instead of photos.

These ideas must be compared on validation patients. The test patients of this project have now been used, so a new
final test would need new patients.

## 8. Conclusion

The project covers the whole process: exploration, split by patient, three models, final test, explanations and
demo application. On new patients, the final model is not significantly better than chance. The most useful
lesson is about method: thousands of images do not replace patients, and only a test on unseen patients shows it.

## 9. Reproducing the results

The commands are in the [README](../README.md). The folds are in `configs/folds.json`, the settings in `configs/`, the
versions in `requirements.txt` and all the scores in `results/`. The images and the trained models are not published.

| | |
|---|---|
| Computer | Windows 11, NVIDIA RTX 2050 (4 GB) |
| Software | Python 3.13, PyTorch 2.14.1, torchvision 0.29.1, CUDA 12.6 |
| Training time, five rounds | CNN 79 min, transfer learning 125 min, fine-tuning 98 min |

## References

1. Hu Q, Whitney HM, Giger ML. *A deep learning methodology for improved breast cancer diagnosis using multiparametric MRI.*
   Scientific Reports, 10, 10536 (2020). https://doi.org/10.1038/s41598-020-67441-4
2. Xue C, Lo G, Ai V, et al. *Classification of Breast Magnetic Resonance Imaging Using 3D Convolution Neural Network: A Pilot
   Study.* Proceedings of the ISMRM, 28, 2314 (2020).
3. Brader P, Spick C, Szolar D, et al. *Development and external validation of a deep learning-based BI-RADS prediction model
   for breast MRI.* European Journal of Radiology, 205, 113267 (2026). https://doi.org/10.1016/j.ejrad.2026.113267
4. Yagis E, Atnafu SW, García Seco de Herrera A, et al. *Effect of data leakage in brain MRI classification using 2D
   convolutional neural networks.* Scientific Reports, 11, 22544 (2021). https://doi.org/10.1038/s41598-021-01681-w
5. Selvaraju RR, Cogswell M, Das A, et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.*
   International Conference on Computer Vision (2017). https://arxiv.org/abs/1610.02391
6. Tan M, Le QV. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* International Conference on Machine
   Learning (2019). https://arxiv.org/abs/1905.11946
