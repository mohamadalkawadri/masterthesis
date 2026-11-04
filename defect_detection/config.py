"""Paths and constants shared by the notebooks."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PARENT = PROJECT_ROOT / "dataset"
MODELS_ROOT = PROJECT_ROOT / "models"
RUNS_ROOT = PROJECT_ROOT / "runs"
RESULTS_ROOT = PROJECT_ROOT / "results"

SEED = 42
SEEDS = (SEED, 0, 1)
DEVICE = 0  # first CUDA GPU

# Training settings of every run
BASELINE = dict(epochs=50, imgsz=640, batch=32, optimizer="auto", patience=15)
