# Defect detection with YOLO

Code for my master thesis: YOLO defect detection on steel, PCB and solar panel images.

## Setup
In PowerShell, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open the notebooks with the `.venv` kernel and run them in order.

## Datasets

| Key | Folder | Images | Classes | Source |
|---|---|---|---|---|
| `neu` | `NEU-DET-Steel-Surface-Defect-Detection-master/` | 1,800 | 6 steel surface defects | [GitHub](https://github.com/siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection) |
| `pcb` | `PCB_DATASET/` | 693 | 6 PCB defects | [Huang & Wei, 2019](https://arxiv.org/abs/1901.08204) |
| `pv` | `PV-Multi-Defect-main/` | 1,106 | 5 solar panel defects | [GitHub](https://github.com/CCNUZFW/PV-Multi-Defect) |

Download each one and unzip it into the project folder under the folder name above.

The PCB `rotation/` folder has no annotations, so it isn't used. Two PV images have no annotation file and are skipped.

## Notebooks

**01_data_preparation** converts the datasets from Pascal VOC to YOLO and writes a split to `dataset/<key>_seed42_<random>/`. NEU and PV are split 70/15/15, stratified by class. PCB is split by board, since all 693 images come from only ten boards: train 01, 04, 06, 08, 09, 11; val 07, 12; test 05, 10. The later notebooks use the newest split.

**02_yolo_versions** trains YOLOv8n, YOLOv10n, YOLO11n, YOLO12n and YOLO26n on each dataset (50 epochs, 640 px, batch 32, seeds 42, 0 and 1) and compares them on mAP, precision, recall, F1 and speed. YOLOv10n and YOLO26n are also scored with their NMS head, see `nms_heads.csv`. The best model per dataset (by validation mAP50-95) goes to `cost_model_inputs.csv`. The 45 runs take several hours.

**03_resolution** retrains the chosen PCB model at 1280 px with the same seeds, because PCB defects are only about 12 px wide at 640. It reuses the 640 runs from notebook 02, so run that first. Batch 32 at 1280 needs a 24 GB GPU; if you lower it, mention it, since image size is then not the only change. PCB in `results/resolution/cost_model_inputs.csv` uses the better size.

**04_cost_model** turns the measured precision and recall into the NPV, ROI, payback and IRR of one inspection station per dataset (5 years, 8%), with break-even values, a ±30% sensitivity analysis, and the value of 1280 px on PCB. The operating assumptions are illustrative and set in one cell. It also picks the confidence threshold on validation by highest NPV instead of highest F1; for that it scores each seed's checkpoint once more and caches the curves as `curves_<split>.npz` in the run folders. Results go to `results/economics/`.

Runs go to `runs/<dataset>/<experiment>/`, tables and figures to `results/<experiment>/`. Finished runs are loaded from `experiment.json` instead of retrained, so a notebook can be restarted.

Shared code is in `defect_detection/`: paths and seed (`config.py`), dataset definitions (`datasets.py`), training and evaluation (`training.py`) and plotting (`plots.py`). Model weights are downloaded to `models/` when missing.
