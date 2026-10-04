"""Paths and constants shared by the notebooks."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PARENT = PROJECT_ROOT / "dataset"
MODELS_ROOT = PROJECT_ROOT / "models"
RUNS_ROOT = PROJECT_ROOT / "runs"

CLASS_NAMES = ("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches")
SEED = 42
DEVICE = 0  # first CUDA GPU
