import json, os

def code(src):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src.split("\n")}

def md(src):
    return {"cell_type":"markdown","metadata":{},"source":src.split("\n")}

cells = []

cells.append(md("""# Offline Signature Verification using CNN
Machine Learning Course Project — Phase 3

This notebook runs the **complete pipeline** end-to-end on Kaggle/Colab (GPU recommended):
dataset loading → preprocessing → augmentation → custom CNN → transfer learning (MobileNetV2)
→ training → evaluation (confusion matrix, ROC, classification report) → Grad-CAM.

> Before running: attach the CEDAR signature dataset (Kaggle: `shreelakshmigp/cedardataset`)
> as a Kaggle input, or download it locally — see `dataset/README.md` in the repo."""))

cells.append(md("## 1. Setup"))
cells.append(code("""!pip -q install tensorflow scikit-learn opencv-python-headless matplotlib seaborn tqdm

import os, re, glob, random, shutil, json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, applications
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

IMG_SIZE = (128, 128)
CHANNELS = 1
BATCH_SIZE = 32
CLASS_NAMES = ["forged", "genuine"]"""))

cells.append(md("## 2. Dataset paths\nUpdate `RAW_DIR` to point at your extracted CEDAR dataset (`full_org/`, `full_forg/`)."))
cells.append(code("""RAW_DIR = "/kaggle/input/cedardataset/signatures"  # <-- update if needed
TRAIN_DIR, VAL_DIR, TEST_DIR = "dataset/train", "dataset/val", "dataset/test"
for d in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    for c in CLASS_NAMES:
        os.makedirs(os.path.join(d, c), exist_ok=True)"""))

cells.append(md("## 3. Writer-independent train/val/test split"))
cells.append(code("""def writer_id(path):
    m = re.search(r"(\\d+)_(\\d+)", os.path.basename(path))
    return int(m.group(1)) if m else None

genuine_files = glob.glob(os.path.join(RAW_DIR, "full_org", "*.png"))
forged_files = glob.glob(os.path.join(RAW_DIR, "full_forg", "*.png"))
writers = sorted({writer_id(f) for f in genuine_files})
random.shuffle(writers)

n = len(writers)
train_w = set(writers[:int(.7*n)])
val_w   = set(writers[int(.7*n):int(.85*n)])
test_w  = set(writers[int(.85*n):])

def assign(files, wset): return [f for f in files if writer_id(f) in wset]

splits = {
    "train": {"genuine": assign(genuine_files, train_w), "forged": assign(forged_files, train_w)},
    "val":   {"genuine": assign(genuine_files, val_w),   "forged": assign(forged_files, val_w)},
    "test":  {"genuine": assign(genuine_files, test_w),  "forged": assign(forged_files, test_w)},
}
dir_map = {"train": TRAIN_DIR, "val": VAL_DIR, "test": TEST_DIR}
for split, classes in splits.items():
    for cls, files in classes.items():
        for f in files:
            shutil.copy(f, os.path.join(dir_map[split], cls, os.path.basename(f)))
    print(split, {k: len(v) for k, v in classes.items()})"""))

cells.append(md("## 4. tf.data pipelines (resize, normalize, augment)"))
cells.append(code("""def load_and_preprocess(path, label, augment=False):
    img = tf.io.read_file(path)
    img = tf.image.decode_png(img, channels=CHANNELS)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    if augment:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, max_delta=0.05)
        img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
    return img, label

def make_dataset(directory, training):
    paths, labels = [], []
    for idx, cls in enumerate(CLASS_NAMES):
        for f in glob.glob(os.path.join(directory, cls, "*.png")):
            paths.append(f); labels.append(idx)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(lambda p, l: load_and_preprocess(p, l, augment=training),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

train_ds = make_dataset(TRAIN_DIR, training=True)
val_ds   = make_dataset(VAL_DIR, training=False)
test_ds  = make_dataset(TEST_DIR, training=False)"""))

cells.append(md("## 5. Model definitions: Custom CNN + Transfer Learning (MobileNetV2)"))
cells.append(code("""def augmentation_head():
    return tf.keras.Sequential([
        layers.RandomRotation(8/360),
        layers.RandomZoom(0.08),
        layers.RandomTranslation(0.06, 0.06, fill_mode="constant", fill_value=1.0),
    ])

def build_custom_cnn(input_shape=(*IMG_SIZE, CHANNELS)):
    inputs = layers.Input(shape=input_shape)
    x = augmentation_head()(inputs)
    for i, f in enumerate([32, 64, 128, 256]):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU(name=f"conv{i+1}_out")(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inputs, outputs, name="custom_cnn")

def build_transfer_model(input_shape=(*IMG_SIZE, CHANNELS), fine_tune=False):
    inputs = layers.Input(shape=input_shape)
    x = augmentation_head()(inputs)
    x = layers.Concatenate()([x, x, x])
    base = applications.MobileNetV2(include_top=False, weights="imagenet",
                                     input_shape=(*IMG_SIZE, 3))
    base.trainable = fine_tune
    if fine_tune:
        for layer in base.layers[:-30]:
            layer.trainable = False
    x = base(x, training=fine_tune)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inputs, outputs, name="transfer_mobilenetv2"), base"""))

cells.append(md("## 6. Train the custom CNN"))
cells.append(code("""def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy",
                   metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                            tf.keras.metrics.Recall(name="recall"),
                            tf.keras.metrics.AUC(name="auc")])
    return model

callbacks = lambda path: [
    tf.keras.callbacks.ModelCheckpoint(path, monitor="val_auc", mode="max", save_best_only=True),
    tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=7, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4),
]

custom_model = compile_model(build_custom_cnn(), 1e-3)
history_custom = custom_model.fit(train_ds, validation_data=val_ds, epochs=40,
                                   callbacks=callbacks("custom_cnn_best.keras"))"""))

cells.append(md("## 7. Train the transfer-learning model (2-stage)"))
cells.append(code("""transfer_model, base = build_transfer_model(fine_tune=False)
compile_model(transfer_model, 1e-3)
history_head = transfer_model.fit(train_ds, validation_data=val_ds, epochs=15,
                                   callbacks=callbacks("transfer_best.keras"))

base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
compile_model(transfer_model, 1e-5)
history_ft = transfer_model.fit(train_ds, validation_data=val_ds, epochs=10,
                                 callbacks=callbacks("transfer_best.keras"))

history_transfer = {k: history_head.history[k] + history_ft.history[k] for k in history_head.history}"""))

cells.append(md("## 8. Training curves"))
cells.append(code("""def plot_curves(history, tag):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(history["accuracy"], label="train"); axes[0].plot(history["val_accuracy"], label="val")
    axes[0].set_title(f"Accuracy - {tag}"); axes[0].legend()
    axes[1].plot(history["loss"], label="train"); axes[1].plot(history["val_loss"], label="val")
    axes[1].set_title(f"Loss - {tag}"); axes[1].legend()
    plt.tight_layout(); plt.savefig(f"training_curves_{tag}.png", dpi=200); plt.show()

plot_curves(history_custom.history, "custom_cnn")
plot_curves(history_transfer, "transfer_mobilenetv2")"""))

cells.append(md("## 9. Evaluation: confusion matrix, ROC, classification report, EER"))
cells.append(code("""def evaluate(model, tag):
    y_true, y_scores = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0).ravel()
        y_scores.extend(preds); y_true.extend(labels.numpy())
    y_true, y_scores = np.array(y_true), np.array(y_scores)
    y_pred = (y_scores >= 0.5).astype(int)

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    fpr, tpr, thr = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    fnr = 1 - tpr
    eer = (fpr[np.nanargmin(np.abs(fpr - fnr))] + fnr[np.nanargmin(np.abs(fpr - fnr))]) / 2

    fig, ax = plt.subplots(figsize=(5,4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0,1]); ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks([0,1]); ax.set_yticklabels(CLASS_NAMES)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i,j], ha="center", va="center")
    ax.set_title(f"Confusion Matrix - {tag}"); plt.colorbar(im)
    plt.tight_layout(); plt.savefig(f"confusion_matrix_{tag}.png", dpi=200); plt.show()

    fig, ax = plt.subplots(figsize=(5,4.5))
    ax.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}"); ax.plot([0,1],[0,1],"--")
    ax.set_title(f"ROC - {tag}"); ax.legend()
    plt.tight_layout(); plt.savefig(f"roc_curve_{tag}.png", dpi=200); plt.show()

    print(tag, "accuracy:", report["accuracy"], "AUC:", roc_auc, "EER:", eer)
    print(json.dumps(report, indent=2))
    return report, cm, roc_auc, eer

report_custom, cm_custom, auc_custom, eer_custom = evaluate(custom_model, "custom_cnn")
report_transfer, cm_transfer, auc_transfer, eer_transfer = evaluate(transfer_model, "transfer_mobilenetv2")"""))

cells.append(md("## 10. Model comparison chart"))
cells.append(code("""metrics = ["accuracy", "precision", "recall", "f1"]
def get_vals(report, auc_v):
    w = report["weighted avg"]
    return [report["accuracy"], w["precision"], w["recall"], w["f1-score"]] + [auc_v]

vals_custom = get_vals(report_custom, auc_custom)
vals_transfer = get_vals(report_transfer, auc_transfer)
labels = metrics + ["roc_auc"]

x = np.arange(len(labels)); width = 0.35
fig, ax = plt.subplots(figsize=(8,5))
ax.bar(x - width/2, vals_custom, width, label="custom_cnn")
ax.bar(x + width/2, vals_transfer, width, label="transfer_mobilenetv2")
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0,1.05); ax.legend()
ax.set_title("Model Comparison")
plt.tight_layout(); plt.savefig("model_comparison.png", dpi=200); plt.show()"""))

cells.append(md("## 11. Grad-CAM visualization (bonus)"))
cells.append(code("""def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(model.inputs,
                                        [model.get_layer(last_conv_layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        class_channel = preds[:, 0]
    grads = tape.gradient(class_channel, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0,1,2))
    heatmap = conv_out[0] @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

# Example usage (uncomment and point to a real test image):
# sample_path = glob.glob(os.path.join(TEST_DIR, "forged", "*.png"))[0]
# img = tf.keras.utils.load_img(sample_path, target_size=IMG_SIZE, color_mode="grayscale")
# img_array = np.expand_dims(tf.keras.utils.img_to_array(img)/255.0, axis=0)
# heatmap = make_gradcam_heatmap(img_array, custom_model, "conv4_out")
# plt.imshow(heatmap); plt.title("Grad-CAM heatmap"); plt.show()"""))

cells.append(md("## 12. Summary\nCollect final numbers here for the report tables (Section 8 'Results' of `report/main.tex`)."))
cells.append(code("""summary = {
    "custom_cnn": {"accuracy": report_custom["accuracy"], "auc": auc_custom, "eer": eer_custom},
    "transfer_mobilenetv2": {"accuracy": report_transfer["accuracy"], "auc": auc_transfer, "eer": eer_transfer},
}
print(json.dumps(summary, indent=2))"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

os.makedirs("/home/claude/sigverify/notebooks", exist_ok=True)
with open("/home/claude/sigverify/notebooks/signature_verification_cnn.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("Notebook written.")
