"""
data_preprocessing.py
----------------------
Loads the raw CEDAR signature images, performs a WRITER-INDEPENDENT
train/val/test split (no signer's signatures appear in more than one split -
this avoids identity leakage and gives a realistic generalization estimate),
resizes and normalizes images, and builds tf.data pipelines with augmentation
for training.

Expected raw layout (see dataset/README.md):
    dataset/raw/signatures/full_org/original_<writer>_<idx>.png   (genuine)
    dataset/raw/signatures/full_forg/forgeries_<writer>_<idx>.png (forged)

Usage:
    python src/data_preprocessing.py
"""

import os
import re
import shutil
import glob
import random

import numpy as np

import config


def _writer_id_from_filename(path, genuine=True):
    """Extract the writer/signer ID from a CEDAR-style filename."""
    name = os.path.basename(path)
    m = re.search(r"(\d+)_(\d+)", name)
    if not m:
        return None
    return int(m.group(1))


def build_writer_independent_split():
    """
    Groups genuine/forged files by writer ID, shuffles writer IDs, and
    assigns whole writers to train/val/test so that no writer's samples
    leak across splits.
    """
    random.seed(config.RANDOM_SEED)

    genuine_files = glob.glob(os.path.join(config.RAW_DIR, "full_org", "*.png"))
    forged_files = glob.glob(os.path.join(config.RAW_DIR, "full_forg", "*.png"))

    if not genuine_files or not forged_files:
        raise FileNotFoundError(
            "Raw signature images not found under "
            f"'{config.RAW_DIR}'. Download the CEDAR dataset first - "
            "see dataset/README.md."
        )

    writers = sorted({_writer_id_from_filename(f) for f in genuine_files})
    random.shuffle(writers)

    n = len(writers)
    n_train = int(n * config.TRAIN_SPLIT)
    n_val = int(n * config.VAL_SPLIT)

    train_writers = set(writers[:n_train])
    val_writers = set(writers[n_train:n_train + n_val])
    test_writers = set(writers[n_train + n_val:])

    def assign(files, writer_set):
        return [f for f in files if _writer_id_from_filename(f) in writer_set]

    splits = {}
    for split_name, wset in [("train", train_writers), ("val", val_writers), ("test", test_writers)]:
        splits[split_name] = {
            "genuine": assign(genuine_files, wset),
            "forged": assign(forged_files, wset),
        }
    return splits


def materialize_split_folders(splits):
    """Copies files into dataset/{train,val,test}/{genuine,forged}/ ."""
    for split_name, class_dict in splits.items():
        split_dir = {"train": config.TRAIN_DIR, "val": config.VAL_DIR, "test": config.TEST_DIR}[split_name]
        for class_name, files in class_dict.items():
            out_dir = os.path.join(split_dir, class_name)
            os.makedirs(out_dir, exist_ok=True)
            for f in files:
                shutil.copy(f, os.path.join(out_dir, os.path.basename(f)))
        print(f"[{split_name}] genuine={len(class_dict['genuine'])} "
              f"forged={len(class_dict['forged'])}")


def build_tf_datasets():
    """
    Builds tf.data.Dataset objects for train/val/test with resizing,
    normalization (0-1 scaling), and on-the-fly augmentation for the
    training set only.
    """
    import tensorflow as tf

    def load_and_preprocess(path, label, augment=False):
        img = tf.io.read_file(path)
        img = tf.image.decode_png(img, channels=config.CHANNELS)
        img = tf.image.resize(img, config.IMG_SIZE)
        img = tf.cast(img, tf.float32) / 255.0  # normalize to [0, 1]

        if augment:
            img = tf.image.random_flip_left_right(img)  # mild augmentation
            img = tf.image.random_brightness(img, max_delta=0.05)
            img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
            # small random rotation via tf.keras.layers is applied in the
            # model's augmentation head (see model.py) rather than here,
            # so that rotation/zoom/shear stay inside the differentiable
            # Keras pipeline and are visualized identically in Grad-CAM.
        return img, label

    def make_dataset(directory, training):
        classes = config.CLASS_NAMES  # ["forged", "genuine"]
        paths, labels = [], []
        for label_idx, cls in enumerate(classes):
            cls_dir = os.path.join(directory, cls)
            for f in glob.glob(os.path.join(cls_dir, "*.png")):
                paths.append(f)
                labels.append(label_idx)

        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if training:
            ds = ds.shuffle(buffer_size=len(paths), seed=config.RANDOM_SEED)
        ds = ds.map(lambda p, l: load_and_preprocess(p, l, augment=training),
                    num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = make_dataset(config.TRAIN_DIR, training=True)
    val_ds = make_dataset(config.VAL_DIR, training=False)
    test_ds = make_dataset(config.TEST_DIR, training=False)
    return train_ds, val_ds, test_ds


if __name__ == "__main__":
    config.set_global_seed()
    print("Building writer-independent split ...")
    splits = build_writer_independent_split()
    print("Copying files into dataset/train, dataset/val, dataset/test ...")
    materialize_split_folders(splits)
    print("Done. Run 'python src/train.py --model custom' next.")
