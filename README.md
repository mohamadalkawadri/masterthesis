# Environment setup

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

## Train and compare

Open `yolo.ipynb` with the `.venv` kernel and run the cells in order. The notebook prepares one 70/15/15 split, trains all three models using reusable `train_model()` and `test_model()` functions, and compares their test metrics.

Each model has a separate folder under `runs/`, containing its best checkpoint and test results. Overall and per-class comparison CSVs are saved in the prepared dataset folder. Repeated training creates numbered run folders.

Training defaults to 50 epochs, image size 640, and batch size 32. If the medium model runs out of GPU memory, lower the batch size for all three models. Use validation results for tuning and test results for final comparison.
