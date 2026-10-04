"""Figures shared by the notebooks."""
from pathlib import Path

from matplotlib.patches import Rectangle
from PIL import Image

from .config import CLASS_NAMES


def draw_labels(ax, image_path, label_path):
    """Show an image with its YOLO label boxes and class names."""
    with Image.open(image_path) as image:
        width, height = image.size
        ax.imshow(image.convert("RGB"))
    for line in Path(label_path).read_text(encoding="utf-8").splitlines():
        cls, xc, yc, bw, bh = map(float, line.split())
        left, top = (xc-bw/2)*width, (yc-bh/2)*height
        ax.add_patch(Rectangle((left, top), bw*width, bh*height, fill=False, edgecolor="lime", linewidth=1.5))
        ax.text(left, top, CLASS_NAMES[int(cls)], va="top", color="yellow", fontsize=7, backgroundcolor="black")
