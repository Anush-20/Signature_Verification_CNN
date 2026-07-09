"""Draws the custom CNN architecture as a PNG figure for the report."""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

blocks = [
    ("Input\n128x128x1", "#dce7f5"),
    ("Augment\nrotate/zoom/\ntranslate", "#fbe8cc"),
    ("Block 1\nConv3x3(32)x2\nBN+ReLU\nMaxPool\n64x64x32", "#dcefe1"),
    ("Block 2\nConv3x3(64)x2\nBN+ReLU\nMaxPool\n32x32x64", "#dcefe1"),
    ("Block 3\nConv3x3(128)x2\nBN+ReLU\nMaxPool\n16x16x128", "#dcefe1"),
    ("Block 4\nConv3x3(256)x2\nBN+ReLU\nMaxPool\n8x8x256", "#dcefe1"),
    ("Global\nAvgPool", "#e6dcf5"),
    ("Dense(128)\nReLU\nDropout 0.5", "#f7dbe0"),
    ("Dense(1)\nSigmoid\nGenuine/Forged", "#dce7f5"),
]

fig, ax = plt.subplots(figsize=(16, 4.2))
x = 0
w, h, gap = 1.55, 2.0, 0.55
centers = []
for i, (label, color) in enumerate(blocks):
    rect = patches.FancyBboxPatch((x, -h / 2), w, h,
                                   boxstyle="round,pad=0.02,rounding_size=0.08",
                                   linewidth=1.4, edgecolor="#333333", facecolor=color)
    ax.add_patch(rect)
    ax.text(x + w / 2, 0, label, ha="center", va="center", fontsize=9)
    centers.append(x + w / 2)
    x += w + gap

for i in range(len(blocks) - 1):
    x0 = centers[i] + w / 2
    x1 = centers[i + 1] - w / 2
    ax.annotate("", xy=(x1, 0), xytext=(x0, 0),
                arrowprops=dict(arrowstyle="->", lw=1.4, color="#333333"))

ax.set_xlim(-0.3, x)
ax.set_ylim(-2.2, 2.2)
ax.axis("off")
ax.set_title("Custom CNN Architecture for Offline Signature Verification\n"
              "(Transfer-learning variant replaces Blocks 1-4 with a MobileNetV2 backbone)",
              fontsize=11)
fig.tight_layout()
out = os.path.join(FIGURES_DIR, "model_architecture.png")
fig.savefig(out, dpi=200)
print("Saved", out)
