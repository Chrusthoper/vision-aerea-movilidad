#!/usr/bin/env python3
"""
Evaluación completa del modelo entrenado en VisDrone.
Genera métricas por clase, mAP@0.5, mAP@0.5:0.95, matriz de confusión,
análisis de errores y curvas de entrenamiento.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Evaluar modelo YOLO en VisDrone")
    parser.add_argument("--weights", type=str, required=True, help="Ruta al checkpoint .pt")
    parser.add_argument("--split", type=str, required=True, help="Ruta a eval/split.json")
    parser.add_argument("--data-root", type=str, required=True, help="Raíz del dataset VisDrone")
    parser.add_argument("--dataset-dir", type=str, required=True, help="Directorio YOLO preparado")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamaño de imagen")
    parser.add_argument("--device", type=str, default="0", help="Dispositivo (0, cpu, etc.)")
    parser.add_argument("--output-dir", type=str, default="eval/model", help="Directorio de salida")
    parser.add_argument("--conf", type=float, default=0.001, help="Umbral de confianza para evaluación")
    parser.add_argument("--iou", type=float, default=0.6, help="Umbral IoU para NMS")
    parser.add_argument("--split-name", type=str, default="val", choices=["val", "test"], help="Split a evaluar")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Cargar modelo
    print(f"[INFO] Cargando modelo desde {args.weights}")
    model = YOLO(args.weights)

    # Cargar split para obtener las clases
    with open(args.split) as f:
        split_data = json.load(f)

    class_names = split_data.get("classes", [
        "pedestrian", "people", "bicycle", "car", "van",
        "truck", "tricycle", "awning-tricycle", "bus", "motor"
    ])

    print(f"[INFO] Clases: {class_names}")

    # Preparar dataset YAML para validación
    data_yaml = os.path.join(args.dataset_dir, "visdrone.yaml")
    if not os.path.exists(data_yaml):
        # Generar dataset YAML temporal
        data_yaml = os.path.join(args.dataset_dir, f"visdrone_{args.split_name}.yaml")
        with open(data_yaml, "w") as f:
            f.write(f"""path: {args.dataset_dir}
train: train/images
val: {args.split_name}/images
test: test/images

nc: {len(class_names)}
names: {class_names}
""")

    # Ejecutar validación oficial de ultralytics
    print(f"[INFO] Ejecutando validación en split '{args.split_name}'...")
    metrics = model.val(
        data=data_yaml,
        split=args.split_name,
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        max_det=902,  # Mismo que en entrenamiento
        verbose=True,
        save_json=True,
        project=args.output_dir,
        name=f"eval_{args.split_name}",
        exist_ok=True,
    )

    # Extraer métricas principales
    results = {
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "fitness": float(metrics.fitness),
    }

    # Métricas por clase
    if hasattr(metrics.box, "ap50") and metrics.box.ap50 is not None:
        per_class = {}
        for i, name in enumerate(class_names):
            if i < len(metrics.box.ap50):
                per_class[name] = {
                    "AP50": float(metrics.box.ap50[i]),
                    "AP50_95": float(metrics.box.ap[i]) if hasattr(metrics.box, "ap") and metrics.box.ap is not None and i < len(metrics.box.ap) else None,
                    "precision": float(metrics.box.p[i]) if hasattr(metrics.box, "p") and metrics.box.p is not None and i < len(metrics.box.p) else None,
                    "recall": float(metrics.box.r[i]) if hasattr(metrics.box, "r") and metrics.box.r is not None and i < len(metrics.box.r) else None,
                }
        results["per_class"] = per_class

    # Guardar métricas
    metrics_path = os.path.join(args.output_dir, f"metricas_{args.split_name}.json")
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[INFO] Métricas guardadas en {metrics_path}")

    # Matriz de confusión
    if hasattr(metrics, "confusion_matrix") and metrics.confusion_matrix is not None:
        cm = metrics.confusion_matrix.matrix
        cm_path = os.path.join(args.output_dir, f"confusion_matrix_{args.split_name}.npy")
        np.save(cm_path, cm)
        print(f"[INFO] Matriz de confusión guardada en {cm_path}")

    # Imprimir resumen
    print("\n" + "=" * 60)
    print("RESUMEN DE EVALUACIÓN")
    print("=" * 60)
    print(f"mAP@0.5:      {results['mAP50']:.4f}")
    print(f"mAP@0.5:0.95: {results['mAP50_95']:.4f}")
    print(f"Precision:    {results['precision']:.4f}")
    print(f"Recall:       {results['recall']:.4f}")
    print(f"Fitness:      {results['fitness']:.4f}")

    if "per_class" in results:
        print("\nPor clase:")
        for name, vals in results["per_class"].items():
            ap50 = vals.get("AP50", 0)
            ap50_95 = vals.get("AP50_95", 0)
            p = vals.get("precision", 0)
            r = vals.get("recall", 0)
            print(f"  {name:20s}  AP50={ap50:.4f}  AP50-95={ap50_95:.4f}  P={p:.4f}  R={r:.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())