#!/usr/bin/env python3
"""
YOLOv8 fine-tuning script for VisDrone aerial detection.

Features:
- Loads sequence-aware split from eval/split.json
- Generates YOLO dataset YAML config
- Fine-tuning with AMP, fixed seed, early stopping
- Saves best.pt and results.csv
- Comprehensive logging and checkpointing
"""

import argparse
import json
import shutil
import sys
import os
from pathlib import Path
from ultralytics import YOLO
import torch
import yaml
import numpy as np
import random


def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[INFO] Seed set to {seed}")


def load_split(split_path: Path):
    """Load the sequence-aware split from JSON."""
    with open(split_path) as f:
        return json.load(f)


def create_yolo_dataset_yaml(split_data, data_root: Path, output_path: Path, classes=None):
    """
    Create YOLO dataset YAML from split data.
    
    Creates symlinks or copies images to YOLO format directories:
    - train/images, train/labels
    - val/images, val/labels
    - test/images, test/labels
    """
    # Default VisDrone classes
    if classes is None:
        classes = [
            "pedestrian", "people", "bicycle", "car", "van",
            "truck", "tricycle", "awning-tricycle", "bus", "motor"
        ]
    
    # Create directory structure
    for split in ["train", "val", "test"]:
        (output_path / split / "images").mkdir(parents=True, exist_ok=True)
        (output_path / split / "labels").mkdir(parents=True, exist_ok=True)
    
    # Process each split
    for split_name in ["train", "val", "test"]:
        print(f"[INFO] Preparing {split_name} split: {len(split_data[split_name])} images")
        
        for item in split_data[split_name]:
            seq = item['sequence']
            img_name = item['image']
            ann_name = item['annotation']
            orig_split = item['original_split']
            
            # Source paths
            src_img = data_root / f"VisDrone2019-DET-{orig_split}" / "images" / img_name
            src_ann = data_root / f"VisDrone2019-DET-{orig_split}" / "annotations" / ann_name
            
            # Destination paths
            dst_img = output_path / split_name / "images" / img_name
            dst_ann = output_path / split_name / "labels" / ann_name
            
            # Copy image
            if src_img.exists():
                shutil.copy2(src_img, dst_img)
            else:
                print(f"[WARN] Image not found: {src_img}")
                continue
            
            # Convert annotation to YOLO format
            if src_ann.exists():
                convert_visdrone_to_yolo(src_ann, dst_ann, src_img)
            else:
                print(f"[WARN] Annotation not found: {src_ann}")
                # Create empty label file
                dst_ann.write_text("")
    
    # Write dataset YAML
    yaml_content = {
        "path": str(output_path.absolute()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {i: name for i, name in enumerate(classes)},
        "nc": len(classes)
    }
    
    with open(output_path / "visdrone.yaml", "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    
    print(f"[INFO] Dataset YAML created at: {output_path / 'visdrone.yaml'}")
    return output_path / "visdrone.yaml"


def convert_visdrone_to_yolo(src_ann: Path, dst_ann: Path, src_img: Path):
    """
    Convert VisDrone annotation format to YOLO format.
    
    VisDrone format: <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
    YOLO format: <class_id> <x_center> <y_center> <width> <height> (normalized)
    """
    from PIL import Image
    
    # Get image dimensions
    try:
        with Image.open(src_img) as img:
            img_w, img_h = img.size
    except Exception as e:
        print(f"[WARN] Could not read image {src_img}: {e}")
        img_w, img_h = 1920, 1080  # fallback
    
    yolo_lines = []
    
    with open(src_ann) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(',')
            if len(parts) < 6:
                continue
            
            # VisDrone format
            x1 = float(parts[0])
            y1 = float(parts[1])
            w = float(parts[2])
            h = float(parts[3])
            score = float(parts[4])
            category = int(parts[5])
            
            # Skip ignored regions (score=0) or invalid categories
            if score == 0 or category < 1 or category > 10:
                continue
            
            # Convert to 0-indexed class
            class_id = category - 1
            
            # Convert to YOLO format (normalized)
            x_center = (x1 + w / 2) / img_w
            y_center = (y1 + h / 2) / img_h
            norm_w = w / img_w
            norm_h = h / img_h
            
            # Clamp to [0, 1]
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            norm_w = max(0, min(1, norm_w))
            norm_h = max(0, min(1, norm_h))
            
            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
    
    dst_ann.write_text("\n".join(yolo_lines))


def train_yolo(config_path: Path, data_yaml: Path, epochs: int, batch: int, imgsz: int,
               device: int, seed: int, patience: int, project: str, name: str,
               resume: bool = False):
    """Train YOLO model with given configuration."""
    
    # Load base config
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    
    # Override with CLI args
    cfg.update({
        "data": str(data_yaml),
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "device": device,
        "seed": seed,
        "patience": patience,
        "project": project,
        "name": name,
        "resume": resume,
    })
    
    print("[INFO] Starting training with config:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")
    
    # Initialize model
    model = YOLO(cfg.get("model", "yolov8n.pt"))
    
    # Train
    results = model.train(**cfg)
    
    # Get best model path
    best_pt = Path(cfg["project"]) / cfg["name"] / "weights" / "best.pt"
    last_pt = Path(cfg["project"]) / cfg["name"] / "weights" / "last.pt"
    results_csv = Path(cfg["project"]) / cfg["name"] / "results.csv"
    
    print(f"\n[INFO] Training complete!")
    print(f"  Best model: {best_pt}")
    print(f"  Last model: {last_pt}")
    print(f"  Results: {results_csv}")
    
    return best_pt, results_csv


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 fine-tuning for VisDrone")
    parser.add_argument("--config", type=Path, default=Path("configs/yolo.yaml"),
                        help="Path to YOLO config YAML")
    parser.add_argument("--split", type=Path, default=Path("eval/split.json"),
                        help="Path to sequence-aware split JSON")
    parser.add_argument("--data-root", type=Path, default=Path.home() / "datasets" / "visdrone",
                        help="Root directory of VisDrone dataset")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/visdrone_yolo"),
                        help="Output directory for YOLO-format dataset")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", type=int, default=0, help="GPU device ID")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--project", type=str, default="runs/train", help="Project directory")
    parser.add_argument("--name", type=str, default="visdrone_yolov8n", help="Run name")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--skip-data-prep", action="store_true", help="Skip dataset preparation")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1 epoch smoke test")
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Verify CUDA
    print(f"[INFO] CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU: {torch.cuda.get_device_name(args.device)}")
        print(f"[INFO] VRAM: {torch.cuda.get_device_properties(args.device).total_memory / 1024**3:.1f} GB")
    
    # Prepare dataset
    if not args.skip_data_prep:
        print("[INFO] Loading split...")
        split_data = load_split(args.split)
        
        print("[INFO] Creating YOLO dataset...")
        data_yaml = create_yolo_dataset_yaml(
            split_data, args.data_root, args.dataset_dir
        )
    else:
        data_yaml = args.dataset_dir / "visdrone.yaml"
        if not data_yaml.exists():
            print(f"[ERROR] Dataset YAML not found: {data_yaml}")
            return 1
    
    # Adjust epochs for smoke test
    if args.smoke_test:
        args.epochs = 1
        args.patience = 1
        args.save_period = 1
        print("[INFO] SMOKE TEST MODE: 1 epoch only")
    
    # Train
    best_pt, results_csv = train_yolo(
        config_path=args.config,
        data_yaml=data_yaml,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        seed=args.seed,
        patience=args.patience,
        project=args.project,
        name=args.name,
        resume=args.resume
    )
    
    # Verify outputs
    if best_pt.exists():
        print(f"\n[SUCCESS] best.pt exists at {best_pt}")
        # Check file size
        size_mb = best_pt.stat().st_size / 1024 / 1024
        print(f"[INFO] best.pt size: {size_mb:.1f} MB")
    else:
        print(f"\n[ERROR] best.pt NOT found at {best_pt}")
        return 1
    
    if results_csv.exists():
        print(f"[SUCCESS] results.csv exists at {results_csv}")
    else:
        print(f"[ERROR] results.csv NOT found at {results_csv}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())