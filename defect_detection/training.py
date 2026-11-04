"""Training and evaluation of the YOLO runs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.metrics import smooth
from ultralytics.utils.torch_utils import get_flops

from .config import BASELINE, DEVICE, RUNS_ROOT


def head_args(model, nms_free_head=True):
    """nms=False selects the NMS-free head of YOLOv10 and YOLO26."""
    has_nms_free_head = getattr(model.model.model[-1], "one2one_cv2", None) is not None
    return {"nms": False} if nms_free_head and has_nms_free_head else {}


def evaluate(weights, data_yaml, split, imgsz, project, conf_index=None, plots=False, nms_free_head=True):
    """Score a checkpoint on one split, at threshold conf_index or, if None, where this split's F1 peaks."""
    model = YOLO(str(weights))
    box = model.val(
        data=str(data_yaml), split=split, imgsz=imgsz, batch=32, device=DEVICE, workers=0, plots=plots,
        project=str(project), name=split, exist_ok=True, verbose=False, **head_args(model, nms_free_head),
    ).box
    np.savez(Path(project) / f"curves_{split}.npz", conf=box.px, precision=box.p_curve.mean(0),
             recall=box.r_curve.mean(0), F1=box.f1_curve.mean(0))

    if conf_index is None:  # same rule as Ultralytics
        conf_index = int(smooth(box.f1_curve.mean(0), 0.1).argmax())
    p, r, f1 = box.p_curve[:, conf_index], box.r_curve[:, conf_index], box.f1_curve[:, conf_index]
    precision, recall = float(p.mean()), float(r.mean())
    return {
        "precision": precision,
        "recall": recall,
        "F1": 2 * precision * recall / (precision + recall + 1e-16),
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
        "conf": float(box.px[conf_index]),
        "conf_index": conf_index,
        "per_class": {
            model.names[int(index)]: {"precision": float(p[i]), "recall": float(r[i]), "F1": float(f1[i]),
                                      "mAP50": float(box.ap50[i]), "mAP50-95": float(box.ap[i])}
            for i, index in enumerate(box.ap_class_index)
        },
    }


def latency_ms(weights, images, imgsz, warmup=10, nms_free_head=True):
    """Mean ms per image, one image at a time after a warm-up."""
    model = YOLO(str(weights))
    head = head_args(model, nms_free_head)
    times = [sum(model.predict(image, imgsz=imgsz, device=DEVICE, verbose=False, **head)[0].speed.values())
             for image in [*images[:warmup], *images]]
    return float(np.mean(times[warmup:]))


def evaluate_run(run_dir, data_yaml, imgsz):
    """Test is scored at the threshold picked on val."""
    weights = run_dir / "weights" / "best.pt"
    model = YOLO(str(weights))
    val = evaluate(weights, data_yaml, "val", imgsz, run_dir)
    test = evaluate(weights, data_yaml, "test", imgsz, run_dir, conf_index=val["conf_index"], plots=True)
    test_images = sorted((Path(data_yaml).parent / "images" / "test").glob("*.jpg"))
    return {
        "params_M": sum(p.numel() for p in model.model.parameters()) / 1e6,
        "GFLOPs": get_flops(model.model, imgsz),
        "nms_free": bool(head_args(model)),
        "ms_per_image": latency_ms(weights, test_images, imgsz),
        **{f"val_{metric}": value for metric, value in val.items()},
        **{f"test_{metric}": value for metric, value in test.items()},
    }


def run_experiment(key, group, name, weights, data_yaml, seed, **overrides):
    """Train and evaluate one run, or load it if already done. Delete evaluation.json to score it again."""
    run_dir = RUNS_ROOT / key / group / name
    experiment_path, evaluation_path = run_dir / "experiment.json", run_dir / "evaluation.json"
    settings = {**BASELINE, **overrides, "seed": seed}

    if not experiment_path.exists():
        model = YOLO(str(weights))
        model.train(
            data=str(data_yaml),
            project=str(run_dir.parent),
            name=run_dir.name,
            exist_ok=True,
            device=DEVICE,
            workers=0,
            deterministic=True,
            cache="ram",
            **settings,
        )
        record = {
            "dataset": key,
            "group": group,
            "name": name,
            "weights": Path(weights).name,
            **settings,
            "epochs_run": len(pd.read_csv(run_dir / "results.csv")),
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "data_yaml": str(data_yaml),
        }
        experiment_path.write_text(json.dumps(record, indent=2))

    record = json.loads(experiment_path.read_text())

    if not evaluation_path.exists():
        evaluation_path.write_text(json.dumps(evaluate_run(run_dir, data_yaml, settings["imgsz"]), indent=2))
    return {**record, **json.loads(evaluation_path.read_text()), "run_dir": str(run_dir)}
