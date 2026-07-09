"""
gradcam.py
----------
Grad-CAM visualization: highlights the regions of a signature image that
most influenced the model's genuine/forged decision. Useful for the
"Discussion" and qualitative error-analysis sections of the report.

Usage:
    python src/gradcam.py --model custom --image path/to/signature.png
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import tensorflow as tf

import config


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        model.inputs, [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = 0
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_and_save(img_path, heatmap, out_path, alpha=0.4):
    img = tf.keras.utils.load_img(img_path, target_size=config.IMG_SIZE,
                                   color_mode="grayscale")
    img = tf.keras.utils.img_to_array(img)
    img_rgb = np.repeat(img, 3, axis=-1).astype(np.uint8)

    heatmap = np.uint8(255 * heatmap)
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]
    jet_heatmap = tf.keras.utils.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img_rgb.shape[1], img_rgb.shape[0]))
    jet_heatmap = tf.keras.utils.img_to_array(jet_heatmap)

    superimposed = jet_heatmap * alpha + img_rgb
    superimposed = tf.keras.utils.array_to_img(superimposed)
    superimposed.save(out_path)
    return out_path


def run(model_path, image_path, last_conv_layer_name="conv4_out"):
    model = tf.keras.models.load_model(model_path)
    img = tf.keras.utils.load_img(image_path, target_size=config.IMG_SIZE,
                                   color_mode="grayscale")
    img_array = tf.keras.utils.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

    fname = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(config.FIGURES_DIR, f"gradcam_{fname}.png")
    overlay_and_save(image_path, heatmap, out_path)
    print(f"Saved Grad-CAM overlay to {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["custom", "transfer"], required=True)
    parser.add_argument("--backbone", choices=["mobilenetv2", "vgg16"], default="mobilenetv2")
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    if args.model == "custom":
        ckpt = os.path.join(config.MODELS_DIR, "custom_cnn_best.keras")
        run(ckpt, args.image, last_conv_layer_name="conv4_out")
    else:
        ckpt = os.path.join(config.MODELS_DIR, f"transfer_{args.backbone}_best.keras")
        run(ckpt, args.image, last_conv_layer_name=args.backbone)
