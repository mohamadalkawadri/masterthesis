"""Train and evaluate Ultralytics YOLO models."""
from pathlib import Path
import json

import torch
import ultralytics
from ultralytics import YOLO

from .config import DEVICE


def save_experiment(run_dir, data_yaml):
    details = {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
               "dataset": str(data_yaml)}
    (run_dir / "environment.json").write_text(json.dumps(details, indent=2), encoding="utf-8")


def train_model(weights, data_yaml, project, name, seed, device=DEVICE, exist_ok=False, **settings):
    """Train one model and return its run folder. `settings` are passed to Ultralytics' train()."""
    model = YOLO(str(weights))
    model.train(
        data=str(data_yaml), seed=seed, device=device, workers=0, deterministic=True,
        project=str(project), name=name, exist_ok=exist_ok, plots=True, **settings,
    )
    run_dir = Path(model.trainer.save_dir)
    save_experiment(run_dir, data_yaml)
    print("Best weights:", run_dir / "weights" / "best.pt")
    return run_dir


def evaluate(weights, data_yaml, split, imgsz, project, device=DEVICE, batch=32, plots=True, verbose=True):
    """Evaluate a checkpoint on one split and return overall and per-class metrics."""
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, device=device, workers=0,
        plots=plots, project=str(project), name=split, exist_ok=True, verbose=verbose,
    )
    return {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "per_class": {model.names[int(index)]: float(ap)
                      for index, ap in zip(metrics.box.ap_class_index, metrics.box.ap)},
    }
