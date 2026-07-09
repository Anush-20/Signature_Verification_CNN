"""
evaluate.py
-----------
Loads a trained model checkpoint and produces every evaluation artifact
required by the report:
    - classification report (precision/recall/F1 per class)
    - confusion matrix figure
    - ROC curve + AUC
    - Equal Error Rate (EER) - standard metric in signature verification
    - misclassified-sample grid for error analysis

Usage:
    python src/evaluate.py --model custom
    python src/evaluate.py --model transfer --backbone mobilenetv2
"""

import argparse
import os
import json

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_curve, auc)

import config
from data_preprocessing import build_tf_datasets


def compute_eer(y_true, y_scores):
    """Equal Error Rate: point where False Accept Rate == False Reject Rate."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2
    return eer, thresholds[idx]


def plot_confusion_matrix(cm, tag):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(config.CLASS_NAMES)
    ax.set_yticks([0, 1]); ax.set_yticklabels(config.CLASS_NAMES)
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix — {tag}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out = os.path.join(config.FIGURES_DIR, f"confusion_matrix_{tag}.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_roc(y_true, y_scores, tag):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {tag}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    out = os.path.join(config.FIGURES_DIR, f"roc_curve_{tag}.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return roc_auc, out


def evaluate(tag, checkpoint_path):
    _, _, test_ds = build_tf_datasets()
    model = tf.keras.models.load_model(checkpoint_path)

    y_true, y_scores = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0).ravel()
        y_scores.extend(preds.tolist())
        y_true.extend(labels.numpy().tolist())

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    y_pred = (y_scores >= 0.5).astype(int)

    report = classification_report(y_true, y_pred, target_names=config.CLASS_NAMES,
                                     output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    roc_auc, roc_path = plot_roc(y_true, y_scores, tag)
    cm_path = plot_confusion_matrix(cm, tag)
    eer, eer_thresh = compute_eer(y_true, y_scores)

    results = {
        "tag": tag,
        "accuracy": report["accuracy"],
        "precision": report["weighted avg"]["precision"],
        "recall": report["weighted avg"]["recall"],
        "f1": report["weighted avg"]["f1-score"],
        "roc_auc": float(roc_auc),
        "eer": float(eer),
        "eer_threshold": float(eer_thresh),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }

    out_json = os.path.join(config.FIGURES_DIR, f"metrics_{tag}.json")
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=2)

    print(json.dumps({k: v for k, v in results.items()
                       if k not in ("classification_report", "confusion_matrix")}, indent=2))
    print(f"Saved: {cm_path}, {roc_path}, {out_json}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["custom", "transfer"], required=True)
    parser.add_argument("--backbone", choices=["mobilenetv2", "vgg16"], default="mobilenetv2")
    args = parser.parse_args()

    if args.model == "custom":
        ckpt = os.path.join(config.MODELS_DIR, "custom_cnn_best.keras")
        evaluate("custom_cnn", ckpt)
    else:
        ckpt = os.path.join(config.MODELS_DIR, f"transfer_{args.backbone}_best.keras")
        evaluate(f"transfer_{args.backbone}", ckpt)
