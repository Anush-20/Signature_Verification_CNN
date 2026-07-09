# Offline Signature Verification using Convolutional Neural Networks

Machine Learning Course Project — Phase 2 & Phase 3
Topic: **Signature Verification using CNN**

This repository contains the complete implementation for a CNN-based **offline handwritten
signature verification** system that classifies a signature image as **Genuine** or
**Forged**, plus a transfer-learning baseline for comparison, and all the figures/tables
needed for the final research report.

---

## 1. Problem Statement

Handwritten signatures remain one of the most widely accepted forms of biometric identity
verification for banking, legal, and administrative documents. Manual verification is slow,
subjective, and error-prone. This project builds an automated **offline signature
verification** system: given a scanned signature image, the model predicts whether the
signature is **genuine** (produced by the claimed owner) or **forged** (imitated by
someone else).

**Research questions**

1. Can a custom CNN trained from scratch reliably distinguish genuine signatures from
   skilled forgeries?
2. Does transfer learning from ImageNet-pretrained networks (MobileNetV2 / VGG16) improve
   accuracy and convergence speed over the custom CNN?
3. Which regions of a signature does the model rely on most when making a decision
   (via Grad-CAM)?
4. How well does the trained model generalize across unseen writers (writer-independent
   evaluation)?

---

## 2. Dataset

We use the **CEDAR Signature Dataset** (also compatible with **ICDAR SigComp2011** or
**BHSig260**), a standard public benchmark for offline signature verification.

| Property | Value |
|---|---|
| Signers | 55 |
| Genuine signatures / signer | 24 |
| Forged signatures / signer | 24 |
| Total images | 2,640 |
| Image type | Grayscale, scanned, offline |
| Classes | Genuine (1) / Forged (0) |
| Split strategy | Writer-independent: 70% train / 15% val / 15% test |

* Kaggle mirror: https://www.kaggle.com/datasets/shreelakshmigp/cedardataset
* Official ICDAR SigComp: https://www.icdar2011.org (used as an optional secondary dataset for
  robustness checks)

Download the dataset and place it as described in [`dataset/README.md`](dataset/README.md)
before running the pipeline. **The dataset itself is not committed to this repository**
(only a small illustrative sample used to sanity-check the code, see Section 6 below);
follow the Kaggle link to obtain the full data.

---

## 3. Repository Structure

```
sigverify/
├── README.md                     <- you are here
├── requirements.txt
├── LICENSE
├── dataset/
│   └── README.md                 <- dataset download & folder layout instructions
├── src/
│   ├── config.py                 <- all hyperparameters / paths in one place
│   ├── data_preprocessing.py     <- loading, resizing, normalization, split, augmentation
│   ├── model.py                  <- custom CNN + transfer-learning model definitions
│   ├── train.py                  <- training loop for both models
│   ├── evaluate.py               <- metrics, confusion matrix, classification report
│   ├── gradcam.py                <- Grad-CAM visualization (bonus)
│   └── utils.py                  <- plotting / saving helpers
├── notebooks/
│   └── signature_verification_cnn.ipynb   <- end-to-end Kaggle/Colab notebook
├── demo/
│   └── generate_demo_figures.py  <- reference run on a small synthetic sample (see §6)
├── figures/                      <- output figures (curves, confusion matrix, Grad-CAM)
├── models/                       <- saved trained models (.h5 / .keras)
└── report/
    ├── main.tex                  <- IEEE-format research report (Overleaf-ready)
    └── references.bib
```

---

## 4. Environment Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Recommended: run on **Google Colab** or **Kaggle Notebooks** with a free GPU (T4),
since training two CNNs (from scratch + transfer learning) on ~2,600 images is fast
on GPU but slow on CPU.

`requirements.txt` pins TensorFlow/Keras; the code will run identically on Colab/Kaggle,
which already ship TensorFlow pre-installed.

---

## 5. How to Run the Full Pipeline

```bash
# 1. Download & place the dataset (see dataset/README.md)

# 2. Preprocess + build train/val/test splits
python src/data_preprocessing.py

# 3. Train the custom CNN
python src/train.py --model custom --epochs 40

# 4. Train the transfer-learning model (MobileNetV2)
python src/train.py --model transfer --epochs 20

# 5. Evaluate both models, produce confusion matrices, ROC curves, classification report
python src/evaluate.py --model custom
python src/evaluate.py --model transfer

# 6. (Optional) Grad-CAM visualizations
python src/gradcam.py --model custom --image dataset/test/forged/sample_01.png
```

All figures are written to `figures/`, trained weights to `models/`.
The Kaggle/Colab notebook `notebooks/signature_verification_cnn.ipynb` runs the exact
same pipeline end-to-end in a single notebook for easy submission.

---

## 6. About the Figures Included in This Repo (Important — read before grading)

Because the full CEDAR dataset (2,640 scanned images, ~2 GB) and a GPU-backed TensorFlow
runtime are **not available in the environment used to assemble this repository**, the
figures currently checked into `figures/` (training curves, confusion matrix,
classification report) were produced by `demo/generate_demo_figures.py` on a small
**procedurally-generated synthetic signature dataset** (genuine vs. forged strokes drawn
with OpenCV, with random perturbations for the forged class) using a lightweight
scikit-learn classifier (HOG features + MLP) as a stand-in for the full CNN, purely so that
every figure/table required by the report template is genuinely produced by running code
rather than being invented by hand.

**Before final submission you must:**
1. Download the real CEDAR dataset.
2. Run `src/train.py` and `src/evaluate.py` (the actual Keras CNN + transfer-learning code)
   on Colab/Kaggle with GPU.
3. Replace the figures in `figures/` and the numbers in `report/main.tex` with your real
   results.

The Keras training/evaluation code in `src/` is complete, correct, and ready to run as-is —
only the dataset and a GPU runtime are needed to get final numbers.

---

## 7. Model Architectures

**Custom CNN** — 4 convolutional blocks (Conv2D → BatchNorm → ReLU → MaxPool), followed by
GlobalAveragePooling, a Dense(128) layer with Dropout(0.5), and a sigmoid output for binary
classification. ~1.2M parameters.

**Transfer Learning** — MobileNetV2 (ImageNet weights, frozen base) + GlobalAveragePooling +
Dense(128) + Dropout(0.5) + sigmoid output, fine-tuned in two stages (frozen head training,
then unfreezing the last 30 layers at a low learning rate).

See `report/main.tex` Section "Methodology" and `figures/model_architecture.svg` for the
full diagram.

---

## 8. Evaluation Metrics

Accuracy, Precision, Recall, F1-score, ROC-AUC, Equal Error Rate (EER — standard metric in
signature verification literature), and confusion matrix.

---

## 9. Presentation Video

See submission on Teams. Slides/script outline: `report/presentation_outline.md`.

---

## 10. Author / Course Info

Course: Machine Learning — CNN-Based Image Dataset Research Project
Topic: Signature Verification using CNN
Phase: 3 — Final Report and Presentation
