"""
utils.py
--------
Small shared helpers: plotting training curves and a model-comparison bar
chart used in the report's Results section.
"""

import os
import json

import matplotlib.pyplot as plt

import config


def plot_training_curves(history, tag):
    """Plots accuracy and loss curves (train vs. val) for one model."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(history["accuracy"], label="train")
    axes[0].plot(history["val_accuracy"], label="val")
    axes[0].set_title(f"Accuracy — {tag}")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history["loss"], label="train")
    axes[1].plot(history["val_loss"], label="val")
    axes[1].set_title(f"Loss — {tag}")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Binary Cross-Entropy")
    axes[1].legend()

    fig.tight_layout()
    out = os.path.join(config.FIGURES_DIR, f"training_curves_{tag}.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_model_comparison(metrics_json_paths, out_name="model_comparison.png"):
    """
    Bar chart comparing Accuracy / Precision / Recall / F1 / ROC-AUC across
    the models listed in metrics_json_paths (outputs of evaluate.py).
    """
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    data = {}
    for p in metrics_json_paths:
        with open(p) as fh:
            d = json.load(fh)
        data[d["tag"]] = [d[m] for m in metrics]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(metrics))
    width = 0.8 / max(len(data), 1)
    for i, (tag, values) in enumerate(data.items()):
        ax.bar([xi + i * width for xi in x], values, width=width, label=tag)

    ax.set_xticks([xi + width * (len(data) - 1) / 2 for xi in x])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.legend()
    fig.tight_layout()
    out = os.path.join(config.FIGURES_DIR, out_name)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out
