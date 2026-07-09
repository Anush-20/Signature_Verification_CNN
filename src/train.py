"""
train.py
--------
Trains either the custom CNN or the transfer-learning model, saves the best
checkpoint, and plots accuracy/loss curves to figures/.

Usage:
    python src/train.py --model custom   --epochs 40
    python src/train.py --model transfer --epochs 20 --backbone mobilenetv2
"""

import argparse
import os
import json

import tensorflow as tf

import config
import model as model_lib
from data_preprocessing import build_tf_datasets
from utils import plot_training_curves


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def get_callbacks(checkpoint_path):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor="val_auc", mode="max",
            save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=config.REDUCE_LR_PATIENCE, verbose=1),
    ]


def train_custom(epochs):
    config.set_global_seed()
    train_ds, val_ds, _ = build_tf_datasets()

    model = model_lib.build_custom_cnn()
    compile_model(model, config.LEARNING_RATE)

    ckpt_path = os.path.join(config.MODELS_DIR, "custom_cnn_best.keras")
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs,
        callbacks=get_callbacks(ckpt_path),
    )
    plot_training_curves(history.history, tag="custom_cnn")
    _save_history(history.history, "custom_cnn")
    return model, history


def train_transfer(epochs_head, epochs_finetune, backbone="mobilenetv2"):
    config.set_global_seed()
    train_ds, val_ds, _ = build_tf_datasets()

    # Stage 1: train classification head with frozen backbone
    model, base = model_lib.build_transfer_model(backbone=backbone, fine_tune=False)
    compile_model(model, config.LEARNING_RATE)
    ckpt_path = os.path.join(config.MODELS_DIR, f"transfer_{backbone}_best.keras")
    history_head = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs_head,
        callbacks=get_callbacks(ckpt_path),
    )

    # Stage 2: unfreeze top layers, fine-tune at low LR
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    compile_model(model, config.FINETUNE_LEARNING_RATE)
    history_ft = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs_finetune,
        callbacks=get_callbacks(ckpt_path),
    )

    combined = {k: history_head.history[k] + history_ft.history[k] for k in history_head.history}
    plot_training_curves(combined, tag=f"transfer_{backbone}")
    _save_history(combined, f"transfer_{backbone}")
    return model, combined


def _save_history(history_dict, tag):
    path = os.path.join(config.FIGURES_DIR, f"history_{tag}.json")
    with open(path, "w") as fh:
        json.dump(history_dict, fh, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["custom", "transfer"], required=True)
    parser.add_argument("--epochs", type=int, default=None,
                         help="epochs for custom CNN, or head-stage epochs for transfer")
    parser.add_argument("--backbone", choices=["mobilenetv2", "vgg16"], default="mobilenetv2")
    args = parser.parse_args()

    if args.model == "custom":
        train_custom(args.epochs or config.CUSTOM_CNN_EPOCHS)
    else:
        train_transfer(
            args.epochs or config.TRANSFER_EPOCHS_HEAD,
            config.TRANSFER_EPOCHS_FINETUNE,
            backbone=args.backbone,
        )
