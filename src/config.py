"""
config.py
---------
Single source of truth for paths and hyperparameters used across the
signature verification pipeline (data_preprocessing.py, model.py, train.py,
evaluate.py, gradcam.py).
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RAW_DIR = os.path.join(DATASET_DIR, "raw", "signatures")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
TEST_DIR = os.path.join(DATASET_DIR, "test")

MODELS_DIR = os.path.join(BASE_DIR, "models")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
IMG_SIZE = (128, 128)      # (height, width) all images resized to this
CHANNELS = 1                # grayscale; set to 3 if using an RGB-only backbone
BATCH_SIZE = 32
CLASS_NAMES = ["forged", "genuine"]   # label 0 = forged, label 1 = genuine

TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------
AUGMENTATION = dict(
    rotation_range=8,
    width_shift_range=0.06,
    height_shift_range=0.06,
    zoom_range=0.08,
    shear_range=0.05,
    fill_mode="constant",
    cval=255,  # pad with white background (signatures are dark strokes on white)
)

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
CUSTOM_CNN_EPOCHS = 40
TRANSFER_EPOCHS_HEAD = 15      # frozen-backbone stage
TRANSFER_EPOCHS_FINETUNE = 10  # fine-tuning stage (unfrozen last layers)
LEARNING_RATE = 1e-3
FINETUNE_LEARNING_RATE = 1e-5
EARLY_STOPPING_PATIENCE = 7
REDUCE_LR_PATIENCE = 4

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_global_seed(seed=RANDOM_SEED):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
