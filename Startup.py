from __future__ import annotations
import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

NEU_CLASSES =("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches",)

def initialize_dataset(root: Path) -> None:
    for split in ("train", "val", "test"):
        (root / "images"/ split).mkdir(parents=True, exist_ok=True)
        (root / "labels"/ split).mkdir(parents= True, exist_ok=True)
        
    dataset_yaml= root/ "data.yaml"
    if not dataset_yaml.exists():
        dataset_yaml.write_text(
            "path: .\n"
            "train: images/train\n"
            "val: images/test\n"
            "names: \n"
            "  0: scratch\n",
            encoding="utf-8"
            )
    print(f"Dataset folder ready at {root.resolve()}")
    print(f"Edit {dataset_yaml} if you need more than one class.")
    
def voc_to_yolo(annotation: Path, label_path: Path) ->None:
    root = ET.parse(annotation).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing image size in {annotation}")
    image_width = float(size.findtext("width", "0"))
    image_height = float(size.findtext("height", "0"))
    lines = []
    for object_node in root.findall("object"):
        class_name= object_node.findtext("name")
        box = object_node.find("bndbox")
        if class_name not in NEU_CLASSES or box is None:
            continue
        xmin= float(box.findtext("xmin", "0"))
        ymin= float(box.findtext("ymin", "0"))
        xmax= float(box.findtext("xmax", "0"))
        ymax= float(box.findtext("ymax", "0"))
        center_x= ((xmin+xmax)/2) / image_width
        center_y= ((ymin+ymax)/2) /image_height
        width = (xmax- xmin) /image_width
        height= (ymax-ymin) / image_height
        class_id= NEU_CLASSES.index(class_name)
        lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else""), encoding="utf-8")
    
def prepare_neu_dataset(source: Path, output:Path, validation_fraction: float, seed: int) -> None:
    train_images = source / "IMAGES"
    train_annotations= source / "ANNOTATIONS"
    test_images= source / "Validation_Images"
    test_annotations = source / "Validation_Annotations"
    if not train_images.is_dir() or not train_annotations.is_dir():
        raise FileNotFoundError("Expected IMAGES / and ANNOTATIONS/ in the NEU-DET folder.")
    
    output.mkdir(parents=True, exist_ok=True)
    image_names =  sorted(path.name for path in train_images.glob("*.jpg"))
    random.Random(seed).shuffle(image_names)
    validation_count =round(len(image_names)* validation_fraction)
    split_names= {
        "val": image_names[:validation_count],
        "train": image_names[validation_count:],
    }
    
    for split, names in split_names.items():
        for image_name in names:
            annotation= train_annotations / f"{Path(image_name).stem}.xml"
            if not annotation.exists():
                raise FileNotFoundError(f"Missing annotation for {image_name}")
            image_target = output / "images" / split / image_name
            label_target = output / "labels" / split / f"{Path(image_name).stem}.txt"
            image_target.parent.mkdir(parents=True, exist_ok= True)
            label_target.parent.mkdir(parents=True, exist_ok= True)
            shutil.copy2(train_images /image_name, image_target)
            voc_to_yolo(annotation, label_target)
    
    for image_path in sorted(test_images.glob("*.jpg")):
        annotation = test_annotations / f"{image_path.stem}.xml"
        if not annotation.exists():
            raise FileNotFoundError(f"Missing annotation for {image_path.name}")
        image_target = output/ "images" / "test" / image_path.name
        label_target = output/ "labels" / "test" / f"{image_path.stem}.txt"
        image_target.parent.mkdir(parents=True, exist_ok= True)
        label_target.parent.mkdir(parents=True, exist_ok= True)
        shutil.copy2(image_path, image_target)
        voc_to_yolo(annotation, label_target)
        
    yaml_lines = [f"path: {output.resolve()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml_lines.extend(f"  {index}: {name}" for index, name in enumerate(NEU_CLASSES))
    (output / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding= "utf-8")
    print(f"Prepared {len(split_names['train'])} train, {len(split_names['val'])} val, and {len(list(test_images.glob('*.jpg')))} test images.")
    print(f"YOLO dataset configuration: {output / 'data.yaml'}")
    
def train_model(data: Path, epochs: int, image_size: int) -> None:
    YOLO = load_yolo()
    model = YOLO(str(Path(__file__).resolve().parent / "models" / "yolo26n.pt"))
    model.train(data = str(data), epochs=epochs, imgsz= image_size, project="runs", name="scratch")
        
def predict(model_path: Path, source: Path, confidence: float)-> None:
    YOLO = load_yolo()
    model= YOLO(str(model_path))
    model.predict(source=str(source), conf= confidence, save= True, project="runs", name= "predictions")

def load_yolo():
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        if "Application Control policy" in str(exc):
            raise RuntimeError(
                "Windows Application Control blocked a PyTorch DLL. "
                "Open Event Viewer > Applications and Services Logs > Microsoft > "
                "Windows > CodeIntegrity > Operational, find the latest block event, "
                "and allow the reported PyTorch DLL (or ask your administrator to do so)."
            ) from exc
        raise
    return YOLO
        
def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO26 to detect steel-surface defects.")
    subparsers = parser.add_subparsers(dest="command", required=True)
        
    init_parser = subparsers.add_parser("init", help="Create a YOLO dataset layout.")
    init_parser.add_argument("--root", type=Path, default=Path("dataset"))
        
    neu_parser = subparsers.add_parser("prepare-neu", help="Convert the NEU-DET VOC dataset to YOLO format.")
    neu_parser.add_argument("--source", type=Path, required=True)
    neu_parser.add_argument("--output", type=Path, default=Path("dataset/neu"))
    neu_parser.add_argument("--val-fraction", type=float, default=0.15)
    neu_parser.add_argument("--seed", type=int, default=42)
    train_parser = subparsers.add_parser("train", help="Train a steel-surface defect detector.")
    train_parser.add_argument("--data", type=Path, default=Path("dataset/neu/data.yaml"))
    train_parser.add_argument("--epochs", type=int, default=50)
    train_parser.add_argument("--imgsz", type=int, default=640)
        
    predict_parser = subparsers.add_parser("predict", help="Predict defects in an image or folder.")
    predict_parser.add_argument("--model", type=Path, default=Path("runs/scratch/weights/best.pt"))
    predict_parser.add_argument("--source", type=Path, required=True)
    predict_parser.add_argument("--conf", type=float, default=0.25)
        
    args = parser.parse_args()
    if args.command == "init":
        initialize_dataset(args.root)
    elif args.command == "prepare-neu":
        prepare_neu_dataset(args.source, args.output, args.val_fraction, args.seed)
    elif args.command == "train":
        train_model(args.data, args.epochs, args.imgsz)
    else:
        predict(args.model, args.source, args.conf)
            
if __name__ == "__main__":
    main()
