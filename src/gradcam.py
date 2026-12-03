#!/usr/bin/env python3
"""
Generar mapas de activación Grad-CAM++ para YOLOv8.
Compatible con ultralytics YOLOv8 (basado en torchvision/CAM).
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO


class GradCAM:
    """Grad-CAM++ implementation for YOLOv8."""

    def __init__(self, model, target_layers):
        self.model = model
        self.target_layers = target_layers
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        for layer_name in self.target_layers:
            layer = self._get_layer(layer_name)
            if layer is not None:
                layer.register_forward_hook(forward_hook)
                layer.register_full_backward_hook(backward_hook)
                print(f"[INFO] Hook registrado en {layer_name}")

    def _get_layer(self, layer_name):
        """Obtener layer por nombre (ej. 'model.22', 'model.15', 'model.9')."""
        try:
            parts = layer_name.split(".")
            module = self.model
            for part in parts:
                module = getattr(module, part)
            return module
        except AttributeError:
            return None

    def __call__(self, input_tensor, target_category=None):
        self.model.zero_grad()
        output = self.model(input_tensor)

        if target_category is None:
            # Usar la detección con mayor confianza
            if hasattr(output[0], 'boxes') and output[0].boxes is not None:
                confs = output[0].boxes.conf
                if len(confs) > 0:
                    target_category = confs.argmax().item()
                else:
                    target_category = 0
            else:
                target_category = 0

        # Backward pass
        if hasattr(output[0], 'boxes'):
            # Para YOLO, necesitamos acceder a los logits brutos
            # Simplificación: usar la suma de todas las predicciones
            score = output[0].boxes.conf.sum() if output[0].boxes is not None else output[0].sum()
        else:
            score = output[0].sum()

        score.backward(retain_graph=True)

        # Grad-CAM++
        gradients = self.gradients
        activations = self.activations

        if gradients is None or activations is None:
            return None

        # Calcular pesos Grad-CAM++
        # alpha = grad^2 / (2*grad^2 + sum(activations * grad^3))
        grad_power2 = gradients ** 2
        grad_power3 = gradients ** 3

        sum_activations = activations.sum(dim=(2, 3), keepdim=True)
        alpha = grad_power2 / (2 * grad_power2 + sum_activations * grad_power3 + 1e-8)

        weights = (alpha * F.relu(gradients)).sum(dim=(2, 3), keepdim=True)

        # Generar heatmap
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)

        # Normalizar
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.squeeze().cpu().numpy()


def overlay_cam(image, cam, alpha=0.5, colormap=cv2.COLORMAP_JET):
    """Superponer CAM sobre imagen original."""
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), colormap)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image_rgb, 1 - alpha, heatmap, alpha, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser(description="Generar Grad-CAM++ para YOLOv8")
    parser.add_argument("--weights", type=str, required=True, help="Ruta al checkpoint .pt")
    parser.add_argument("--source", type=str, required=True, help="Imagen o directorio de imágenes")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamaño de imagen")
    parser.add_argument("--device", type=str, default="0", help="Dispositivo")
    parser.add_argument("--output-dir", type=str, default="eval/interpretabilidad", help="Directorio salida")
    parser.add_argument("--layers", type=str, default="model.9,model.15,model.22", help="Capas objetivo (P3,P4,P5)")
    parser.add_argument("--alpha", type=float, default=0.5, help="Transparencia overlay")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Cargar modelo
    print(f"[INFO] Cargando modelo desde {args.weights}")
    model = YOLO(args.weights)

    # Obtener capas objetivo (P3, P4, P5 del cuello de YOLOv8)
    target_layers = args.layers.split(",")

    # Preparar Grad-CAM
    gradcam = GradCAM(model.model.model, target_layers)

    # Obtener imágenes
    source_path = Path(args.source)
    if source_path.is_file():
        image_files = [source_path]
    elif source_path.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
        image_files = list(source_path.rglob("*"))[:20]
        image_files = [f for f in image_files if f.suffix.lower() in exts]
    else:
        print(f"[ERROR] Fuente no válida: {args.source}")
        return 1

    print(f"[INFO] Procesando {len(image_files)} imágenes")

    for img_path in image_files:
        # Leer y preprocesar imagen
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Preprocesar como lo hace YOLO
        from ultralytics.data.augment import LetterBox
        letterbox = LetterBox(new_shape=args.imgsz, auto=False)
        img_resized = letterbox(image=img)
        img_tensor = torch.from_numpy(img_resized.transpose(2, 0, 1)).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(args.device)

        # Generar CAM para cada capa
        for layer_name in target_layers:
            cam = gradcam(img_tensor)
            if cam is None:
                print(f"[WARN] No se pudo generar CAM para {layer_name}")
                continue

            # Redimensionar CAM a imagen original
            cam_resized = cv2.resize(cam, (img.shape[1], img.shape[0]))

            # Superponer
            overlay = overlay_cam(img, cam_resized, alpha=args.alpha)

            # Guardar
            layer_safe = layer_name.replace(".", "_")
            out_name = f"{img_path.stem}_gradcam_{layer_safe}.jpg"
            out_path = os.path.join(args.output_dir, out_name)
            cv2.imwrite(out_path, overlay)
            print(f"[INFO] Guardado: {out_path}")

    print(f"\n[INFO] Grad-CAM completado. Resultados en {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())