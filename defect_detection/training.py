"""Train and evaluate Ultralytics YOLO models."""
from pathlib import Path
import json
import logging

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import get_gpu_info

from .config import DEVICE


class HideGpuDetails(logging.Filter):
    """Replace GPU names and memory sizes in Ultralytics' log messages with "GPU"."""

    def __init__(self):
        super().__init__()
        indices = range(torch.cuda.device_count()) if torch.cuda.is_available() else ()
        # Longest first, so "name, memory" is replaced before the name alone
        self.details = sorted({text for index in indices
                               for text in (get_gpu_info(index), torch.cuda.get_device_name(index))},
                              key=len, reverse=True)

    def filter(self, record):
        message = record.getMessage()
        for text in self.details:
            message = message.replace(text, "GPU")
        record.msg, record.args = message, ()
        return True


if not any(isinstance(f, HideGpuDetails) for f in LOGGER.filters):
    LOGGER.addFilter(HideGpuDetails())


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


def f1_score(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate(weights, data_yaml, split, imgsz, project, device=DEVICE, batch=32, plots=True, verbose=True):
    """Evaluate a checkpoint on one split and return overall and per-class metrics."""
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, device=device, workers=0,
        plots=plots, project=str(project), name=split, exist_ok=True, verbose=verbose,
    )
    box = metrics.box
    per_class = {
        model.names[int(index)]: {"precision": float(box.p[i]), "recall": float(box.r[i]), "F1": float(box.f1[i]),
                                  "mAP50": float(box.ap50[i]), "mAP50-95": float(box.ap[i])}
        for i, index in enumerate(box.ap_class_index)
    }
    return {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "F1": f1_score(float(box.mp), float(box.mr)),
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
        "per_class": per_class,
    }


def time_inference(weights, image_paths, imgsz, device=DEVICE, warmup=10):
    """Median milliseconds per image when predicting one image at a time, as on an inspection line.
    Includes Ultralytics' pre-processing, inference and post-processing, after `warmup` untimed predictions."""
    model = YOLO(str(weights))
    for _ in range(warmup):
        model.predict(image_paths[0], imgsz=imgsz, device=device, verbose=False)
    times = [sum(model.predict(path, imgsz=imgsz, device=device, verbose=False)[0].speed.values())
             for path in image_paths]
    return float(np.median(times))
