"""Source datasets and the YOLO splits prepared from them by notebook 01."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .config import DATASET_PARENT, PROJECT_ROOT


@dataclass(frozen=True)
class SourceDataset:
    title: str
    root: Path
    class_names: tuple
    folders: tuple
    category: Optional[Callable[[Path], str]] = None
    # Whole groups (e.g. physical boards) go to one split each, so near-duplicates never cross splits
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
        # All 693 images show only ten physical boards, numbered at the start of the file name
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


def latest_data_yaml(key):
    """Return the data.yaml of the newest split prepared for one dataset."""
    data_yamls = sorted(DATASET_PARENT.glob(f"{key}_seed*/data.yaml"), key=lambda path: path.stat().st_mtime)
    assert data_yamls, f"No prepared {key} dataset found. Run notebook 01 first."
    return data_yamls[-1]
