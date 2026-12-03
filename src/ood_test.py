#!/usr/bin/env python3
"""
Prueba Out-of-Distribution (OOD) para evaluar robustez del modelo.
Usa imágenes que NO son de VisDrone (ej. COCO val, imágenes propias, etc.)
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Prueba OOD en modelo YOLO")
    parser.add_argument("--weights", type=str, required=True, help="Ruta al checkpoint .pt")
    parser.add_argument("--ood-dir", type=str, required=True, help="Directorio con imágenes OOD")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamaño de imagen")
    parser.add_argument("--device", type=str, default="0", help="Dispositivo")
    parser.add_argument("--conf", type=float, default=0.25, help="Umbral confianza")
    parser.add_argument("--output-dir", type=str, default="eval/robustez", help="Directorio salida")
    parser.add_argument("--num-images", type=int, default=50, help="Número de imágenes a evaluar")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Cargar modelo
    print(f"[INFO] Cargando modelo desde {args.weights}")
    model = YOLO(args.weights)

    # Obtener imágenes OOD
    ood_dir = Path(args.ood_dir)
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    image_files = [f for f in ood_dir.rglob("*") if f.suffix.lower() in image_extensions]

    if not image_files:
        print(f"[ERROR] No se encontraron imágenes en {args.ood_dir}")
        return 1

    # Seleccionar subconjunto aleatorio
    import random
    random.seed(42)
    if len(image_files) > args.num_images:
        image_files = random.sample(image_files, args.num_images)

    print(f"[INFO] Evaluando {len(image_files)} imágenes OOD")

    results = {
        "num_images": len(image_files),
        "total_detections": 0,
        "detections_per_image": [],
        "class_counts": {},
        "confidence_stats": {"mean": 0, "std": 0, "min": 1.0, "max": 0.0},
        "images_with_detections": 0,
        "images_without_detections": 0,
    }

    all_confidences = []

    for img_path in image_files:
        result = model.predict(
            source=str(img_path),
            imgsz=args.imgsz,
            device=args.device,
            conf=args.conf,
            verbose=False,
            save=False,
        )[0]

        detections = []
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls in zip(boxes, confs, classes):
                class_name = model.names.get(cls, str(cls))
                detections.append({
                    "class": class_name,
                    "confidence": float(conf),
                    "bbox": box.tolist(),
                })
                all_confidences.append(float(conf))
                results["class_counts"][class_name] = results["class_counts"].get(class_name, 0) + 1

            results["images_with_detections"] += 1
        else:
            results["images_without_detections"] += 1

        results["detections_per_image"].append({
            "image": str(img_path),
            "num_detections": len(detections),
            "detections": detections,
        })
        results["total_detections"] += len(detections)

    # Estadísticas de confianza
    if all_confidences:
        results["confidence_stats"] = {
            "mean": float(np.mean(all_confidences)),
            "std": float(np.std(all_confidences)),
            "min": float(np.min(all_confidences)),
            "max": float(np.max(all_confidences)),
        }

    # Guardar resultados
    output_path = os.path.join(args.output_dir, "ood_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[INFO] Resultados OOD guardados en {output_path}")

    # Visualizar algunas detecciones
    vis_dir = os.path.join(args.output_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    for i, det in enumerate(results["detections_per_image"][:10]):
        if det["num_detections"] > 0:
            img = cv2.imread(det["image"])
            for d in det["detections"]:
                x1, y1, x2, y2 = map(int, d["bbox"])
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{d['class']} {d['confidence']:.2f}"
                cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            out_path = os.path.join(vis_dir, f"ood_{i}_{Path(det['image']).name}")
            cv2.imwrite(out_path, img)

    # Resumen
    print("\n" + "=" * 60)
    print("RESUMEN PRUEBA OOD")
    print("=" * 60)
    print(f"Imágenes evaluadas:     {results['num_images']}")
    print(f"Con detecciones:        {results['images_with_detections']}")
    print(f"Sin detecciones:        {results['images_without_detections']}")
    print(f"Total detecciones:      {results['total_detections']}")
    print(f"Confianza media:        {results['confidence_stats']['mean']:.4f}")
    print(f"Detecciones por clase:")
    for cls, count in sorted(results["class_counts"].items(), key=lambda x: -x[1]):
        print(f"  {cls:20s}: {count}")

    return 0


if __name__ == "__main__":
    sys.exit(main())