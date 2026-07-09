# Presentation Video Outline — Signature Verification using CNN
Target length: 6–9 minutes. Record with slides + a short screen-recorded walkthrough
of the notebook/figures (e.g., OBS Studio, Zoom local recording, or PowerPoint's
built-in recorder).

## Slide 1 — Title
Project title, your name, course name.

## Slide 2 — Problem (30–45s)
- Why signature verification matters (banking, legal documents).
- Offline vs. online verification — this project is offline (image only).
- One sentence: "genuine vs. forged" binary classification.

## Slide 3 — Dataset (45s)
- CEDAR dataset: 55 writers, 24 genuine + 24 forged each, 2,640 images.
- Show `figures/dataset_samples.png`.
- Mention writer-independent split and why it matters (no identity leakage).

## Slide 4 — Research Questions (30s)
Read the 4 research questions from the report Introduction.

## Slide 5 — Methodology (60–90s)
- Preprocessing: grayscale, resize 128x128, normalize.
- Augmentation: rotation/zoom/translation/brightness.
- Show `figures/model_architecture.png` and briefly narrate each block.
- Two models: custom CNN (from scratch) vs. MobileNetV2 (transfer learning,
  2-stage training: frozen head then fine-tune).

## Slide 6 — Implementation Workflow (45s)
- Walk through the repo structure quickly: `src/data_preprocessing.py` →
  `src/train.py` → `src/evaluate.py` → `src/gradcam.py`.
- Mention it runs end-to-end on Colab/Kaggle with GPU.

## Slide 7/8 — Results (90–120s)
- Show `figures/training_curves_*.png`, explain train vs val convergence.
- Show `figures/confusion_matrix_*.png` and `figures/roc_curve_*.png`.
- Show the model comparison table/chart (`figures/model_comparison.png`).
- State headline numbers (accuracy, F1, AUC, EER) for both models.

## Slide 9 — Grad-CAM / Qualitative Analysis (30–45s)
- Show a Grad-CAM overlay, explain what region the model focused on.

## Slide 10 — Limitations & Future Work (30–45s)
- Reference-run caveat if using demo figures (be transparent, same as the report).
- Skilled vs. random forgery distinction, Siamese network extension,
  cross-dataset testing, larger backbones.

## Slide 11 — Conclusion (20–30s)
- Restate what was built and the key takeaway comparing the two models.

## Closing
- Thank the audience, mention GitHub repo link on screen.
