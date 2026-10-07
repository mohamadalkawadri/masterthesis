# Environment setup
<!-- TODO: write from where the dataset were downloaded -->
With Python installed, open PowerShell in the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Models

Pretrained weights are stored in `models/`, from Ultralytics' official release:

- [YOLO26n (nano)](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt)
- [YOLO26s (small)](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt)
- [YOLO26m (medium)](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt)
- [YOLO26l (large)](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt)

Notebook 01 downloads any of these that are missing.

Notebook 02 downloads the nano weights of YOLOv8, YOLOv10, YOLO11 and YOLO12 into `models/` when they are missing.

## Notebooks

Open the notebooks with the `.venv` kernel and run them in order.

Code used by both notebooks lives in the `neu_det/` package. Code used by only one notebook stays in that notebook.

- `config.py`: project paths, defect classes, seed, and the CUDA device.
- `training.py`: `train_model()` and `evaluate()`.
- `plots.py`: `draw_labels()` for showing ground-truth boxes.

### 01 Data preparation and YOLO26 scales

`01_data_preparation_and_yolo26_scales.ipynb` prepares one 70/15/15 split, trains the YOLO26 nano, small, medium and large models, and compares their test metrics.

Each model has a separate folder under `runs/`, containing its best checkpoint and test results. Overall and per-class comparison CSVs are saved in the prepared dataset folder. Repeated training creates numbered run folders.

Training defaults to 50 epochs, image size 640, and batch size 32. If the large model runs out of GPU memory, lower the batch size for all four models. Use validation results for tuning and test results for final comparison.

### 02 YOLO versions and training settings

`02_yolo_versions_and_training_settings.ipynb` reuses the split from notebook 01 and runs three experiments:

1. Five YOLO generations at nano scale (YOLOv8n, YOLOv10n, YOLO11n, YOLO12n, YOLO26n).
2. YOLO26n retrained with extra seeds, to measure run-to-run noise.
3. YOLO26n with one training setting changed at a time: image size, optimizer, augmentation, transfer learning and training length.

It then selects a final model on validation mAP50-95 and reports its test results. Runs are saved under `runs/experiments/`, and tables (CSV) and figures (PNG and PDF) under `results/`. Finished runs are loaded from their `experiment.json` instead of being retrained, so the notebook can be restarted. All 17 training runs take several hours on one GPU.
