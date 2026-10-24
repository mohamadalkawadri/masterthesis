# Environment setup
<!-- TODO: write from where the dataset were downloaded -->
With Python installed, open PowerShell in the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Datasets

Notebook 01 converts three Pascal VOC datasets to YOLO format. They are defined in `defect_detection/datasets.py`:

| Key | Folder | Images | Classes |
|---|---|---|---|
| `neu` | `NEU-DET-Steel-Surface-Defect-Detection-master/` | 1,800 | 6 steel surface defects |
| `pcb` | `PCB_DATASET/` | 693 | 6 PCB defects |
| `pv` | `PV-Multi-Defect-main/` | 1,106 | 5 solar panel defects |

The PCB `rotation/` folder is not used because it has no annotations. Two PV images without annotation files are skipped.

## Models

Notebook 02 downloads the COCO-pretrained nano weights of YOLOv8, YOLOv10, YOLO11, YOLO12 and YOLO26 from Ultralytics' official release into `models/` when they are missing.

## Notebooks

Open the notebooks with the `.venv` kernel and run them in order.

Code used by both notebooks lives in the `defect_detection/` package. Code used by only one notebook stays in that notebook.

- `config.py`: project paths, seed, and the CUDA device.
- `datasets.py`: the source datasets (folders and class names) and `latest_data_yaml()` for finding a prepared split.
- `training.py`: `train_model()`, `evaluate()` (overall and per-class precision, recall, F1 and mAP, and inference time per image).
- `plots.py`: `draw_labels()` for showing ground-truth boxes.

### 01 Data preparation

`01_data_preparation.ipynb` prepares a split of every dataset in `dataset/<key>_seed42_<random>/`, each with its own `data.yaml`. Running it again creates new folders; notebook 02 uses the newest one.

- NEU-DET and PV get a seeded, stratified 70/15/15 split: NEU-DET by the class in the file name, PV by the rarest class in each image.
- PCB is split by physical board, because its 693 images show only ten boards. Train gets boards 01, 04, 06, 08, 09 and 11 (481 images), validation 07 and 12 (120), and test 05 and 10 (92). Every board contains all six classes.

### 02 YOLO versions

`02_yolo_versions.ipynb` trains five YOLO generations at nano scale (YOLOv8n, YOLOv10n, YOLO11n, YOLO12n, YOLO26n) on all three datasets with the same settings: 50 epochs, image size 640, batch size 32. Each model is trained with three seeds (42, 0 and 1). It reports, for every model and dataset, the mean over the seeds of:

- validation and test mAP50 and mAP50-95, precision, recall and F1, overall and per class;
- each model's rank on each dataset with its standard deviation over the seeds, to show whether the ranking changes between domains and which differences are noise;
- inference time per image on the test images.

YOLOv10n and YOLO26n are scored with their NMS-free head, and also through their NMS head to show what the NMS-free head costs (`nms_heads.csv`).

The best model per dataset is picked on mean validation mAP50-95, and its mean test precision, recall and inference time are saved to `results/versions/cost_model_inputs.csv` for the cost model. Runs are saved under `runs/<dataset>/versions/<model>/seed<seed>/`, and tables (CSV) and figures (PNG and PDF) under `results/versions/`. Finished runs are loaded from their `experiment.json` instead of being retrained, so the notebook can be restarted. The 45 runs (30 of them for the extra seeds) take several hours on one GPU.
