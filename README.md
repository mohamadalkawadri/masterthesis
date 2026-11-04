# Defect detection with YOLO

Code for my master thesis: YOLO defect detection on steel, PCB and solar panel images.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open the notebooks with the `.venv` kernel and run them in order.

## Datasets

Unzip each dataset into the project folder under the folder name below.

| Key | Folder | Images | Classes | Source |
|---|---|---|---|---|
| `neu` | `NEU-DET-Steel-Surface-Defect-Detection-master/` | 1,800 | 6 steel surface defects | [GitHub](https://github.com/siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection) |
| `pcb` | `PCB_DATASET/` | 693 | 6 PCB defects | [Huang & Wei, 2019](https://arxiv.org/abs/1901.08204) |
| `pv` | `PV-Multi-Defect-main/` | 1,106 | 5 solar panel defects | [GitHub](https://github.com/CCNUZFW/PV-Multi-Defect) |

The PCB `rotation/` folder has no annotations and isn't used. Two PV images have no annotation file and are skipped.

## Notebooks

- **01_data_preparation:** converts the datasets to YOLO format in `dataset/<key>_seed42/`. NEU and PV are split 70/15/15. PCB is split by board (train 01, 04, 06, 08, 09, 11; val 07, 12; test 05, 10). If the split changes, delete `runs/` as well.
- **02_yolo_versions:** trains YOLOv8n, YOLOv10n, YOLO11n, YOLO12n and YOLO26n on each dataset with three seeds and picks the best per dataset on validation mAP50-95. The 45 runs take several hours.
- **03_resolution:** retrains the chosen PCB model at 1280 px with batch 8, since batch 32 doesn't fit in 24 GB. It reuses the 640 runs from notebook 02.
- **04_cost_model:** turns precision and recall into NPV, ROI, payback and IRR for one inspection station per dataset, with break-even values and sensitivity. It also picks the confidence threshold by highest NPV. The operating assumptions are illustrative.

## Output

Runs go to `runs/` and tables and figures to `results/`. Finished runs are loaded instead of retrained. Delete a run's `evaluation.json` to score it again without retraining.

Shared code is in `defect_detection/`. Model weights are downloaded to `models/` when missing.
