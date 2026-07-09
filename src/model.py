"""
model.py
--------
Defines two architectures compared in this project:

1. build_custom_cnn()  - a CNN trained from scratch, purpose-built for
   signature verification.
2. build_transfer_model() - MobileNetV2 pretrained on ImageNet, used as a
   frozen feature extractor and then partially fine-tuned.

Both models take a single signature image and output a scalar in [0, 1]
(probability the signature is GENUINE).
"""

import tensorflow as tf
from tensorflow.keras import layers, models, applications

import config


def _augmentation_head():
    """Differentiable augmentation layers applied only during training."""
    return tf.keras.Sequential([
        layers.RandomRotation(config.AUGMENTATION["rotation_range"] / 360.0),
        layers.RandomZoom(config.AUGMENTATION["zoom_range"]),
        layers.RandomTranslation(
            config.AUGMENTATION["height_shift_range"],
            config.AUGMENTATION["width_shift_range"],
            fill_mode="constant",
            fill_value=1.0,  # white background after normalization to [0,1]
        ),
    ], name="augmentation")


def build_custom_cnn(input_shape=None):
    """
    4-block CNN:
        [Conv-BN-ReLU-Conv-BN-ReLU-MaxPool-Dropout] x 4
        -> GlobalAveragePooling -> Dense(128) -> Dropout(0.5) -> Dense(1, sigmoid)

    ~1.2M trainable parameters - small enough to train from scratch on a
    few thousand signature images without severe overfitting.
    """
    if input_shape is None:
        input_shape = (*config.IMG_SIZE, config.CHANNELS)

    inputs = layers.Input(shape=input_shape)
    x = _augmentation_head()(inputs)

    filters = [32, 64, 128, 256]
    for i, f in enumerate(filters):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False,
                           name=f"conv{i+1}_a")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(f, 3, padding="same", use_bias=False,
                           name=f"conv{i+1}_b")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU(name=f"conv{i+1}_out")(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.2)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs, name="custom_cnn")
    return model


def build_transfer_model(input_shape=None, backbone="mobilenetv2", fine_tune=False,
                          fine_tune_at_layer=100):
    """
    Transfer-learning model using an ImageNet-pretrained backbone.

    Signatures are single-channel; the backbone expects 3 channels, so we
    tile the grayscale input to 3 channels before feeding the backbone.

    Args:
        fine_tune: if True, unfreezes layers from `fine_tune_at_layer` onward
            for a low-learning-rate fine-tuning stage (stage 2 of training).
    """
    if input_shape is None:
        input_shape = (*config.IMG_SIZE, config.CHANNELS)

    inputs = layers.Input(shape=input_shape)
    x = _augmentation_head()(inputs)
    if config.CHANNELS == 1:
        x = layers.Concatenate()([x, x, x])  # grayscale -> pseudo-RGB

    if backbone == "mobilenetv2":
        base = applications.MobileNetV2(include_top=False, weights="imagenet",
                                         input_shape=(*config.IMG_SIZE, 3))
    elif backbone == "vgg16":
        base = applications.VGG16(include_top=False, weights="imagenet",
                                   input_shape=(*config.IMG_SIZE, 3))
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    base.trainable = fine_tune
    if fine_tune:
        for layer in base.layers[:fine_tune_at_layer]:
            layer.trainable = False

    x = base(x, training=fine_tune)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs, name=f"transfer_{backbone}")
    return model, base


if __name__ == "__main__":
    m1 = build_custom_cnn()
    m1.summary()
    m2, _ = build_transfer_model()
    m2.summary()
