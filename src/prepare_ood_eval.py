#!/usr/bin/env python3
"""Prepara un conjunto OOD (imágenes + anotaciones VisDrone) en formato YOLO.

Uso:
    python src/prepare_ood_eval.py --ood-dir eval/ood_test --output-dir eval/ood_yolo

Genera:
    eval/ood_yolo/val/images/*.jpg
    eval/ood_yolo/val/labels/*.txt
    eval/ood_yolo/visdrone.yaml
"""
import argparse
import shutil
from pathlib import Path

from PIL import Image

CLASSES = ["pedestrian", "people", "bicycle", "car", "van",
           "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def convert(src: Path, dst: Path, img_w: int, img_h: int) -> int:
    lines = []
    for line in src.read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) < 6:
            continue
        x, y, w, h = map(float, parts[:4])
        score, cat = float(parts[4]), int(parts[5])
        if score == 0 or cat < 1 or cat > 10:
            continue
        cx, cy = (x + w / 2) / img_w, (y + h / 2) / img_h
        nw, nh = w / img_w, h / img_h
        lines.append(f"{cat - 1} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    dst.write_text("\n".join(lines))
    return len(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ood-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    img_dir = args.output_dir / "val" / "images"
    lbl_dir = args.output_dir / "val" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    n_img = n_obj = 0
    for img_path in sorted(args.ood_dir.glob("*.jpg")):
        ann = img_path.with_suffix(".txt")
        if not ann.exists():
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        shutil.copy2(img_path, img_dir / img_path.name)
        n_obj += convert(ann, lbl_dir / (img_path.stem + ".txt"), w, h)
        n_img += 1

    yaml = args.output_dir / "visdrone.yaml"
    yaml.write_text(
        f"path: {args.output_dir.resolve()}\n"
        "train: val/images\nval: val/images\ntest: val/images\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n"
    )
    print(f"[OK] {n_img} imágenes, {n_obj} objetos -> {args.output_dir}")


if __name__ == "__main__":
    main()
