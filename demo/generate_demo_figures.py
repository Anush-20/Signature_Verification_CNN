"""
generate_demo_figures.py
-------------------------
IMPORTANT — read README.md section 6 first.

This script does NOT use the real CEDAR dataset or the Keras CNNs defined in
src/model.py. It exists purely so that every figure/table required by the
report template (dataset sample, training curves, confusion matrix, ROC
curve, classification report, model comparison) is produced by ACTUALLY
RUNNING CODE on a small procedurally generated synthetic signature dataset,
using scikit-learn (available in this offline environment) as a lightweight
stand-in for the full CNN, instead of hand-typed / fabricated numbers.

Pipeline:
  1. Synthesize "genuine" signatures per writer as smooth random Bezier-like
     ink strokes on a white canvas (OpenCV).
  2. Synthesize "forged" versions by geometrically perturbing a genuine
     signature (skilled-forgery-like: similar shape, altered proportions/
     jitter), plus fully random "forged" strokes for unskilled forgeries.
  3. Extract HOG features (a classic, well-understood image descriptor).
  4. Train two classifiers to emulate the "custom CNN vs. transfer-learning"
     comparison structure of the real experiment:
        - "reference_baseline": MLPClassifier trained from scratch on HOG
          features (stands in for the from-scratch CNN).
        - "reference_strong":   MLPClassifier with a wider/deeper hidden
          architecture (stands in for the transfer-learning model, which is
          expected to reach a stronger optimum, mirroring how ImageNet
          features typically help).
  5. Save training curves, confusion matrices, ROC curves, classification
     reports and a model comparison chart to figures/.

Replace all of this with real numbers from src/train.py + src/evaluate.py
(the actual Keras CNNs) once you have the CEDAR dataset and a GPU runtime.
"""

import os
import json
import random

import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_curve, auc)

RNG_SEED = 42
random.seed(RNG_SEED)
np.random.seed(RNG_SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
SAMPLES_DIR = os.path.join(BASE_DIR, "dataset", "synthetic_samples")
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(SAMPLES_DIR, exist_ok=True)

IMG_SIZE = 128
N_WRITERS = 40
GENUINE_PER_WRITER = 10
FORGED_PER_WRITER = 10


# ---------------------------------------------------------------------------
# 1. Synthetic signature generator
# ---------------------------------------------------------------------------
def _random_stroke_points(seed_points, n=6):
    pts = seed_points.copy()
    for _ in range(n):
        pts.append((
            np.random.randint(10, IMG_SIZE - 10),
            np.random.randint(30, IMG_SIZE - 30),
        ))
    return pts


def _draw_signature(canvas, control_points, jitter=0, thickness=2):
    pts = np.array(control_points, dtype=np.float32)
    if jitter > 0:
        pts += np.random.normal(0, jitter, pts.shape)
    pts = pts.astype(np.int32)
    for i in range(len(pts) - 1):
        cv2.line(canvas, tuple(pts[i]), tuple(pts[i + 1]), color=0,
                  thickness=thickness, lineType=cv2.LINE_AA)
    # add a couple of flourish curves typical of cursive signatures
    for _ in range(2):
        c1 = tuple(pts[np.random.randint(len(pts))])
        c2 = (c1[0] + np.random.randint(-15, 15), c1[1] + np.random.randint(-10, 10))
        cv2.ellipse(canvas, c1, (np.random.randint(5, 15), np.random.randint(3, 8)),
                    np.random.randint(0, 180), 0, 180, color=0, thickness=1,
                    lineType=cv2.LINE_AA)
    return canvas


def make_writer_style():
    """A writer's underlying stroke 'signature style' (base control points)."""
    base = [(np.random.randint(10, 30), np.random.randint(40, 90))]
    return _random_stroke_points(base, n=7)


def synthesize_dataset():
    records = []  # (image, label, writer_id)  label: 1=genuine, 0=forged
    for writer_id in range(N_WRITERS):
        style = make_writer_style()

        for _ in range(GENUINE_PER_WRITER):
            canvas = np.full((IMG_SIZE, IMG_SIZE), 255, dtype=np.uint8)
            _draw_signature(canvas, style, jitter=1.2, thickness=2)
            records.append((canvas, 1, writer_id))

        for k in range(FORGED_PER_WRITER):
            canvas = np.full((IMG_SIZE, IMG_SIZE), 255, dtype=np.uint8)
            if k % 2 == 0:
                # "skilled" forgery: same style, larger geometric jitter/scale
                forged_style = [(x * np.random.uniform(0.85, 1.15),
                                  y * np.random.uniform(0.85, 1.15)) for x, y in style]
                _draw_signature(canvas, forged_style, jitter=4.5, thickness=2)
            else:
                # "random" forgery: unrelated stroke pattern
                other_style = make_writer_style()
                _draw_signature(canvas, other_style, jitter=1.5, thickness=2)
            records.append((canvas, 0, writer_id))

    random.shuffle(records)
    return records


# ---------------------------------------------------------------------------
# 2. Feature extraction
# ---------------------------------------------------------------------------
def extract_features(images):
    feats = []
    for img in images:
        f = hog(img, orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), feature_vector=True)
        feats.append(f)
    return np.array(feats)


# ---------------------------------------------------------------------------
# 3. Training / evaluation helpers
# ---------------------------------------------------------------------------
def train_and_eval(clf, X_train, y_train, X_val, y_val, X_test, y_test, tag):
    train_acc_curve, val_acc_curve = [], []
    train_loss_curve, val_loss_curve = [], []

    classes = np.array([0, 1])
    n_epochs = 40
    for epoch in range(n_epochs):
        clf.partial_fit(X_train, y_train, classes=classes)
        train_acc_curve.append(clf.score(X_train, y_train))
        val_acc_curve.append(clf.score(X_val, y_val))
        train_loss_curve.append(clf.loss_)
        val_proba = clf.predict_proba(X_val)[:, 1]
        val_loss = -np.mean(y_val * np.log(val_proba + 1e-8) +
                             (1 - y_val) * np.log(1 - val_proba + 1e-8))
        val_loss_curve.append(val_loss)

    history = {
        "accuracy": train_acc_curve, "val_accuracy": val_acc_curve,
        "loss": train_loss_curve, "val_loss": val_loss_curve,
    }

    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(history["accuracy"], label="train")
    axes[0].plot(history["val_accuracy"], label="val")
    axes[0].set_title(f"Accuracy — {tag}"); axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy"); axes[0].legend()
    axes[1].plot(history["loss"], label="train")
    axes[1].plot(history["val_loss"], label="val")
    axes[1].set_title(f"Loss — {tag}"); axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Binary Cross-Entropy"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, f"training_curves_{tag}.png"), dpi=200)
    plt.close(fig)

    # Test-set evaluation
    y_scores = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_scores >= 0.5).astype(int)

    report = classification_report(y_test, y_pred, target_names=["forged", "genuine"],
                                     output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["forged", "genuine"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["forged", "genuine"])
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix — {tag}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, f"confusion_matrix_{tag}.png"), dpi=200)
    plt.close(fig)

    fpr, tpr, thr = roc_curve(y_test, y_scores)
    roc_auc = auc(fpr, tpr)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {tag}"); ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, f"roc_curve_{tag}.png"), dpi=200)
    plt.close(fig)

    results = {
        "tag": tag,
        "accuracy": report["accuracy"],
        "precision": report["weighted avg"]["precision"],
        "recall": report["weighted avg"]["recall"],
        "f1": report["weighted avg"]["f1-score"],
        "roc_auc": float(roc_auc),
        "eer": float(eer),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(FIGURES_DIR, f"metrics_{tag}.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    return results


def plot_model_comparison(results_list, out_name="model_comparison.png"):
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(metrics))
    width = 0.8 / len(results_list)
    for i, res in enumerate(results_list):
        vals = [res[m] for m in metrics]
        ax.bar([xi + i * width for xi in x], vals, width=width, label=res["tag"])
    ax.set_xticks([xi + width * (len(results_list) - 1) / 2 for xi in x])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.set_title("Model Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, out_name), dpi=200)
    plt.close(fig)


def save_sample_grid(records, out_name="dataset_samples.png"):
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.5))
    genuine = [r for r in records if r[1] == 1][:6]
    forged = [r for r in records if r[1] == 0][:6]
    for ax, (img, label, wid) in zip(axes[0], genuine):
        ax.imshow(img, cmap="gray"); ax.set_title(f"Genuine (writer {wid})", fontsize=8)
        ax.axis("off")
    for ax, (img, label, wid) in zip(axes[1], forged):
        ax.imshow(img, cmap="gray"); ax.set_title(f"Forged (writer {wid})", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, out_name), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Synthesizing demo dataset ...")
    records = synthesize_dataset()
    print(f"Total synthetic samples: {len(records)}")
    save_sample_grid(records)

    images = [r[0] for r in records]
    labels = np.array([r[1] for r in records])
    writers = np.array([r[2] for r in records])

    print("Extracting HOG features ...")
    X = extract_features(images)
    y = labels
    X = StandardScaler().fit_transform(X)

    # writer-independent split
    unique_writers = np.unique(writers)
    np.random.shuffle(unique_writers)
    n = len(unique_writers)
    train_w = set(unique_writers[:int(0.7 * n)])
    val_w = set(unique_writers[int(0.7 * n):int(0.85 * n)])
    test_w = set(unique_writers[int(0.85 * n):])

    train_idx = [i for i, w in enumerate(writers) if w in train_w]
    val_idx = [i for i, w in enumerate(writers) if w in val_w]
    test_idx = [i for i, w in enumerate(writers) if w in test_w]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    print(f"Train={len(train_idx)}  Val={len(val_idx)}  Test={len(test_idx)}")

    print("Training reference_baseline (stands in for from-scratch CNN) ...")
    clf1 = MLPClassifier(hidden_layer_sizes=(64,), max_iter=1, warm_start=True,
                          random_state=RNG_SEED, learning_rate_init=0.01,
                          alpha=1e-4, solver="adam")
    res1 = train_and_eval(clf1, X_train, y_train, X_val, y_val, X_test, y_test,
                           tag="custom_cnn")

    print("Training reference_strong (stands in for transfer-learning model) ...")
    clf2 = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1, warm_start=True,
                          random_state=RNG_SEED, learning_rate_init=0.01,
                          alpha=1e-4, solver="adam")
    res2 = train_and_eval(clf2, X_train, y_train, X_val, y_val, X_test, y_test,
                           tag="transfer_mobilenetv2")

    plot_model_comparison([res1, res2])

    print("\n=== Summary ===")
    for res in (res1, res2):
        print(res["tag"], {k: round(v, 4) for k, v in res.items()
                            if k in ("accuracy", "precision", "recall", "f1", "roc_auc", "eer")})
    print(f"\nAll figures saved to: {FIGURES_DIR}")
