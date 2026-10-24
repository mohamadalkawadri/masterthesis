"""Train and evaluate Ultralytics YOLO models."""
from pathlib import Path

from ultralytics import YOLO

from .config import DEVICE


def train_model(weights, data_yaml, project, name, seed, device=DEVICE, exist_ok=False, **settings):
    """Train one model and return its run folder. `settings` go to Ultralytics' train()."""
    model = YOLO(str(weights))
    model.train(
        data=str(data_yaml), seed=seed, device=device, workers=0, deterministic=True,
        project=str(project), name=name, exist_ok=exist_ok, plots=True, **settings,
    )
    return Path(model.trainer.save_dir)


def evaluate(weights, data_yaml, split, imgsz, project, device=DEVICE, batch=32, plots=True, verbose=True,
             nms_free_head=True):
    """Evaluate a checkpoint on one split and return overall and per-class metrics.
    `nms_free_head=False` scores NMS-free models through their NMS head instead."""
    model = YOLO(str(weights))
    # Ultralytics uses the NMS head by default; nms=False selects the NMS-free head (YOLOv10, YOLO26)
    nms_free = nms_free_head and getattr(model.model.model[-1], "one2one_cv2", None) is not None
    metrics = model.val(
        data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, device=device, workers=0, plots=plots,
        project=str(project), name=split, exist_ok=True, verbose=verbose, nms=False if nms_free else None,
    )
    box = metrics.box
    precision, recall = float(box.mp), float(box.mr)
    per_class = {
        model.names[int(index)]: {"precision": float(box.p[i]), "recall": float(box.r[i]), "F1": float(box.f1[i]),
                                  "mAP50": float(box.ap50[i]), "mAP50-95": float(box.ap[i])}
        for i, index in enumerate(box.ap_class_index)
    }
    return {
        "precision": precision,
        "recall": recall,
        "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
        "ms_per_image": sum(metrics.speed.values()),  # batched pre-processing, inference and post-processing
        "nms_free": nms_free,
        "per_class": per_class,
    }
