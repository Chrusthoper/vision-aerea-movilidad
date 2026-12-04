#!/usr/bin/env python3
"""Mapas de activación (feature maps) de YOLOv8n sobre imágenes VisDrone.

Técnica sin gradientes: se registra un hook forward en una capa del backbone/neck
y se promedia la activación por canal. No es Grad-CAM (no usa gradientes); sirve
para mostrar qué regiones activan las features de cada escala.

Uso:
    python src/activation_map.py --weights best.pt --source img.jpg --device cuda:0
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

LAYERS = {"p3": 15, "p4": 18, "p5": 21}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--output-dir", default="eval/interpretabilidad")
    ap.add_argument("--layer", default="p4", choices=list(LAYERS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--alpha", type=float, default=0.45)
    args = ap.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = YOLO(args.weights)
    net = model.model.to(device).eval()
    seq = net.model
    idx = LAYERS[args.layer]

    captured = {}

    def hook(_m, _inp, out):
        captured["act"] = out.detach()

    seq[idx].register_forward_hook(hook)

    img = cv2.imread(args.source)
    if img is None:
        raise SystemExit(f"No se pudo leer {args.source}")
    lb = LetterBox(new_shape=args.imgsz, auto=False)
    resized = lb(image=img)
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0

    with torch.no_grad():
        _ = net(tensor)
    act = captured["act"]
    cam = act.mean(dim=1, keepdim=True)
    cam = torch.nn.functional.interpolate(cam, size=img.shape[:2], mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 1 - args.alpha, heat, args.alpha, 0)

    # Panel: original | heatmap | overlay
    panel = np.concatenate([img, heat, overlay], axis=1)
    out = Path(args.output_dir) / f"{Path(args.source).stem}_activacion_{args.layer}.jpg"
    cv2.imwrite(str(out), panel)
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
