"""Figures shared by the notebooks."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
GREY = "#55554f"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.8,
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def draw_labels(ax, image_path, label_path, class_names):
    """Show an image with its YOLO label boxes and class names."""
    with Image.open(image_path) as image:
        width, height = image.size
        ax.imshow(image.convert("RGB"))
    for line in Path(label_path).read_text(encoding="utf-8").splitlines():
        cls, xc, yc, bw, bh = map(float, line.split())
        left, top = (xc-bw/2)*width, (yc-bh/2)*height
        ax.add_patch(Rectangle((left, top), bw*width, bh*height, fill=False, edgecolor="lime", linewidth=1.5))
        ax.text(left, top, class_names[int(cls)], va="top", color="yellow", fontsize=7, backgroundcolor="black")
