# Literature review

Six publications: four on breast MRI classification, one on lesion types that are hard to classify,
and one on data leakage. Two different problems must not be confused:

- **Benign or malignant (2 classes):** the reference is usually a biopsy. Most studies do this.
- **ACR / BI-RADS category (several classes):** the reference is the opinion of a radiologist. This is
  the problem of this project, and it has been studied much less.

## Overview

| Study | Classes | Data | Model | Main result |
|---|---|---|---|---|
| Hu et al., 2020 [1] | Benign / malignant | 616 women, 927 lesions | Pretrained VGG19 + SVM | AUC 0.87 with two MRI sequences |
| Hu et al., 2021 [2] | Benign / malignant | 1,979 women, 1,990 lesions | Pretrained CNN + SVM | AUC 0.93 on a separate test set |
| Zhou et al., 2021 [3] | Benign / malignant | 150 patients | ResNet50 and radiomics | Test accuracy 83.3% (ResNet50) |
| Xue et al., 2020 [4] | 3 groups of BI-RADS | 153 women | 3D CNN from scratch | Test accuracy 90% on 30 breasts |
| Brader et al., 2026 [5] | BI-RADS prediction | 12,421 exams, 158 for the external test | Deep learning model | AUC 0.767, radiologists 0.913 |
| Yagis et al., 2021 [6] | Brain diseases | 4 brain MRI datasets | 2D CNNs | Leakage adds 29 to 55 points of accuracy |

These numbers cannot be compared directly: the patients, the classes and the metrics are different.

## 1. Hu, Whitney and Giger, 2020: transfer learning with two MRI sequences

- **Problem:** separate benign and malignant lesions using dynamic (DCE) and T2-weighted MRI.
- **Data:** 927 lesions from 616 women. Lesions of BI-RADS category 4, 5 or 6 were confirmed by
  histopathology.
- **Method:** a VGG19 network pretrained on ImageNet turns the images into features, without being
  trained again. A support vector machine (SVM) then classifies them. The evaluation is a nested
  five-fold cross-validation, and all the lesions of a patient stay in the same fold.
- **Results:** AUC 0.85 [0.82, 0.88] with DCE only, and 0.87 [0.84, 0.89] when the features of both
  sequences are combined.
- **Contribution:** shows that combining sequences helps. The authors consider feature extraction less
  expensive than fine-tuning and more suitable for small medical datasets.
- **Limitations:** the pretrained network needs 2D images, so part of the MRI information is lost.
- **Use in this project:** the same evaluation (five folds, by patient) and the same first idea for
  transfer learning (a frozen pretrained network).

## 2. Hu et al., 2021: using the whole dynamic acquisition

- **Problem:** use the volume and the time information of DCE-MRI to separate benign and malignant
  lesions.
- **Data:** 1,990 lesions (1,494 malignant, 496 benign) from 1,979 women. Training on the exams of
  2015-2016 and test on 535 lesions of 2017.
- **Method:** features from a CNN and an SVM. The volume is reduced to two dimensions with a maximum
  intensity projection, either on the images or on the features inside the network.
- **Results:** AUC 0.91 [0.87, 0.94] with projected images and 0.93 [0.91, 0.96] with projected
  features (p = 0.03).
- **Contribution:** combining the slices inside the network keeps more information than combining them
  before.
- **Limitation for this project:** two classes only, and about 57 times more patients.
- **Use in this project:** one image alone is not enough to describe a breast. Here, the predictions of
  all the images of a breast are averaged.

## 3. Zhou et al., 2021: lesions without a clear mass

- **Problem:** classify non-mass lesions, which have no clear shape, as benign or malignant.
- **Data:** 150 patients (104 malignant, 46 benign), confirmed by histopathology. The first 70% of the
  cases were used for training and the last 30% for the test.
- **Method:** ResNet50 on three maps describing how the contrast enters and leaves the tissue,
  compared with radiomics (measured shape and texture features) and an SVM.
- **Results:** test accuracy 83.3% for ResNet50 and 77.5% for radiomics.
- **Contribution:** the BI-RADS descriptions of benign and malignant lesions overlap a lot.
- **Limitations:** small dataset, one hospital, no external test.
- **Use in this project:** even radiologists have difficulty with some categories, so mistakes between
  neighbouring ACR categories are expected.

## 4. Xue et al., 2020: BI-RADS groups with a 3D CNN

This is the closest study to this project. It is a conference abstract, not a full article.

- **Problem:** predict the BI-RADS category of a breast from DCE-MRI.
- **Data:** 153 women, one hospital. Four radiologists gave the BI-RADS category of each breast.
- **Method:** a 13-layer 3D CNN trained from scratch on the first image after contrast injection. The
  categories are grouped in three: 1-2, 3-4 and 5. Ten-fold cross-validation, then a test on 30 breasts.
- **Results:** 84.4% accuracy in cross-validation and 90% on the test breasts.
- **Contribution:** one of the first networks for BI-RADS classification on breast MRI.
- **Limitations:** small dataset. Categories 3 and 4 are hard to separate. The abstract does not say
  whether the two breasts of a patient were kept in the same set, so leakage cannot be excluded.
- **Difference with this project:** three groups instead of four categories, the whole breast volume
  instead of single images, and about four times more patients.

## 5. Brader et al., 2026: BI-RADS prediction with an external test

- **Problem:** predict the BI-RADS category and check the model in another centre.
- **Data:** 12,421 breast MRI exams from three institutions, with the BI-RADS category given by
  radiologists. External test on 158 exams (21 malignant, 137 benign).
- **Method:** deep learning model trained on the BI-RADS categories, then evaluated for the detection of
  malignant cases.
- **Results:** AUC 0.767 [0.693, 0.830], against 0.913 [0.857, 0.952] for the radiologists.
- **Contribution:** a test on other machines and other protocols, which few studies do.
- **Limitation:** the model is clearly below the radiologists, even with thousands of exams.
- **Use in this project:** with 35 patients, modest scores are expected and must be presented honestly.

## 6. Yagis et al., 2021: the effect of data leakage

- **Problem:** measure how much the scores increase when the images of one patient are in both the
  training and test sets.
- **Data:** four datasets of brain MRI (OASIS, ADNI, PPMI and a local one).
- **Method:** the same 2D CNNs are evaluated twice, with a split by image and with a split by patient.
- **Results:** the split by image adds 30, 29, 48 and 55 points of accuracy. With **random labels**, it
  still gives about 96% accuracy, against 50% with a split by patient.
- **Contribution:** proves that a high score can come only from recognizing the patients. The effect is
  strongest on small datasets.
- **Use in this project:** this is why all the images of a patient stay in the same fold.

## What this review means for the project

1. **Split by patient** and use five folds, as in [1]. With only 35 patients, leakage would be severe [6].
2. **Transfer learning first with a frozen network**, which suits small datasets [1], then compare it
   with fine-tuning.
3. **Give a result per breast**, because the ACR category describes the breast and not one image.
4. **Expect lower scores than the two-class studies.** Four categories are harder than two, the
   reference is an opinion and not a biopsy, and the dataset is much smaller.

## References

1. Hu Q, Whitney HM, Giger ML. *A deep learning methodology for improved breast cancer diagnosis using
   multiparametric MRI.* Scientific Reports, 10, 10536 (2020).
   https://doi.org/10.1038/s41598-020-67441-4
2. Hu Q, Whitney HM, Li H, Ji Y, Liu P, Giger ML. *Improved Classification of Benign and Malignant
   Breast Lesions Using Deep Feature Maximum Intensity Projection MRI in Breast Cancer Diagnosis Using
   Dynamic Contrast-enhanced MRI.* Radiology: Artificial Intelligence, 3, e200159 (2021).
   https://doi.org/10.1148/ryai.2021200159 (abstract consulted)
3. Zhou J, Liu YL, Zhang Y, et al. *BI-RADS Reading of Non-Mass Lesions on DCE-MRI and Differential
   Diagnosis Performed by Radiomics and Deep Learning.* Frontiers in Oncology, 11, 728224 (2021).
   https://doi.org/10.3389/fonc.2021.728224
4. Xue C, Lo G, Ai V, Wong OOL, Law MWK, Yuan J. *Classification of Breast Magnetic Resonance Imaging
   Using 3D Convolution Neural Network: A Pilot Study.* Proceedings of the ISMRM, 28, 2314 (2020).
   https://cds.ismrm.org/protected/20MProceedings/PDFfiles/2314.html
5. Brader P, Spick C, Szolar D, et al. *Development and external validation of a deep learning-based
   BI-RADS prediction model for breast MRI.* European Journal of Radiology, 205, 113267 (2026).
   https://doi.org/10.1016/j.ejrad.2026.113267 (abstract consulted)
6. Yagis E, Atnafu SW, García Seco de Herrera A, et al. *Effect of data leakage in brain MRI
   classification using 2D convolutional neural networks.* Scientific Reports, 11, 22544 (2021).
   https://doi.org/10.1038/s41598-021-01681-w
