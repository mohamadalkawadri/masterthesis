"""Source datasets and the YOLO splits prepared from them by notebook 01."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .config import DATASET_PARENT, PROJECT_ROOT, SEED


@dataclass(frozen=True)
class SourceDataset:
    title: str
    root: Path
    class_names: tuple
    folders: tuple
    category: Optional[Callable[[Path], str]] = None
    # Images of one group (a PCB board) stay in one split
    group: Optional[Callable[[Path], str]] = None
    split_groups: Optional[dict] = None


DATASETS = {
    "neu": SourceDataset(
        title="NEU-DET steel surface",
        root=PROJECT_ROOT / "NEU-DET-Steel-Surface-Defect-Detection-master",
        class_names=("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"),
        folders=(("IMAGES/*.jpg", "ANNOTATIONS/{stem}.xml"),
                 ("Validation_Images/*.jpg", "Validation_Annotations/{stem}.xml")),
        category=lambda image_path: image_path.stem.rsplit("_", 1)[0],
    ),
    "pcb": SourceDataset(
        title="PKU-Market-PCB",
        root=PROJECT_ROOT / "PCB_DATASET",
        class_names=("missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"),
        folders=(("images/*/*.jpg", "Annotations/{folder}/{stem}.xml"),),
        # File names start with the board number
        group=lambda image_path: image_path.name.split("_")[0],
        split_groups={"train": ("01", "04", "06", "08", "09", "11"), "val": ("07", "12"), "test": ("05", "10")},
    ),
    "pv": SourceDataset(
        title="PV-Multi-Defect solar panels",
        root=PROJECT_ROOT / "PV-Multi-Defect-main",
        class_names=("broken", "hot_spot", "black_border", "scratch", "no_electricity"),
        folders=(("JPEGImages/*.jpg", "Annotations/{stem}.xml"),),
    ),
}


def dataset_root(key, seed=SEED):
    return DATASET_PARENT / f"{key}_seed{seed}"


def data_yaml(key, seed=SEED):
    path = dataset_root(key, seed) / "data.yaml"
    return path
