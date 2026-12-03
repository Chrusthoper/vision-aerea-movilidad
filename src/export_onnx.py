#!/usr/bin/env python3
"""
Exportar modelo YOLO entrenado a ONNX para inferencia optimizada.
"""

import argparse
import os
import sys
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Exportar modelo YOLO a ONNX")
    parser.add_argument("--weights", type=str, required=True, help="Ruta al checkpoint .pt")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamaño de imagen")
    parser.add_argument("--batch", type=int, default=1, help="Batch size para exportación")
    parser.add_argument("--device", type=str, default="cpu", help="Dispositivo para exportación")
    parser.add_argument("--output", type=str, default=None, help="Ruta de salida .onnx")
    parser.add_argument("--simplify", action="store_true", default=True, help="Simplificar modelo ONNX")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--dynamic", action="store_true", default=False, help="Batch dinámico")
    parser.add_argument("--half", action="store_true", default=False, help="FP16 precision")
    args = parser.parse_args()

    # Cargar modelo
    print(f"[INFO] Cargando modelo desde {args.weights}")
    model = YOLO(args.weights)

    # Determinar ruta de salida
    if args.output is None:
        weights_path = Path(args.weights)
        args.output = str(weights_path.with_suffix(".onnx"))

    print(f"[INFO] Exportando a ONNX: {args.output}")
    print(f"[INFO] Configuración: imgsz={args.imgsz}, batch={args.batch}, opset={args.opset}")

    # Exportar
    exported_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        simplify=args.simplify,
        opset=args.opset,
        dynamic=args.dynamic,
        half=args.half,
        verbose=True,
    )

    print(f"[SUCCESS] Modelo exportado a: {exported_path}")

    # Verificar modelo ONNX
    try:
        import onnx
        onnx_model = onnx.load(exported_path)
        onnx.checker.check_model(onnx_model)
        print(f"[INFO] Modelo ONNX válido. Inputs: {[i.name for i in onnx_model.graph.input]}, Outputs: {[o.name for o in onnx_model.graph.output]}")
    except Exception as e:
        print(f"[WARN] No se pudo verificar modelo ONNX: {e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())