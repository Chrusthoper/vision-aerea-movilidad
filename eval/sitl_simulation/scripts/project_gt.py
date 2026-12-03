#!/usr/bin/env python3
"""
Project 3D bounding boxes from Gazebo logical_camera to 2D image coordinates.
Generates ground truth annotations for evaluation (FASE 6C).
"""
import json
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Any, Tuple
import argparse


# Mapeo modelos Gazebo → Clases VisDrone
MODEL_TO_VISDRONE = {
    'vehicle_sedan': 'car',
    'vehicle_bus': 'bus',
    'vehicle_van': 'van',
    'vehicle_truck': 'truck',
    'vehicle_motorcycle': 'motor',
    'vehicle_bicycle': 'bicycle',
    'person_walking': 'pedestrian',
    'person_standing': 'people',
    'vehicle_tricycle': 'tricycle',
    'vehicle_awning_tricycle': 'awning-tricycle',
}

VISDRONE_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor"
]

CLASS_TO_ID = {name: i for i, name in enumerate(VISDRONE_CLASSES)}


def project_3d_bbox_to_2d(
    bbox_3d: Dict[str, Dict[str, float]],
    camera_matrix: np.ndarray,
    camera_pose: Dict[str, float]  # x, y, z, qx, qy, qz, qw
) -> List[Tuple[int, int, int, int]]:
    """
    Proyecta bounding box 3D (8 vértices) a 2D usando matriz de cámara.
    Retorna lista de (xmin, ymin, xmax, ymax) para cada objeto.
    """
    # Extraer vértices del bbox 3D
    min_pt = np.array([bbox_3d['min']['x'], bbox_3d['min']['y'], bbox_3d['min']['z']])
    max_pt = np.array([bbox_3d['max']['x'], bbox_3d['max']['y'], bbox_3d['max']['z']])

    # 8 vértices del cubo
    vertices_3d = np.array([
        [min_pt[0], min_pt[1], min_pt[2]],
        [max_pt[0], min_pt[1], min_pt[2]],
        [max_pt[0], max_pt[1], min_pt[2]],
        [min_pt[0], max_pt[1], min_pt[2]],
        [min_pt[0], min_pt[1], max_pt[2]],
        [max_pt[0], min_pt[1], max_pt[2]],
        [max_pt[0], max_pt[1], max_pt[2]],
        [min_pt[0], max_pt[1], max_pt[2]],
    ])

    # Transformar de coords cámara (logical_camera ya está en frame cámara)
    # logical_camera reporta en frame de la cámara, así que solo proyectamos
    # Aplicar matriz de cámara: u = fx * X/Z + cx, v = fy * Y/Z + cy
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]

    vertices_2d = []
    for v in vertices_3d:
        if v[2] > 0.01:  # Frente a la cámara
            u = fx * v[0] / v[2] + cx
            v_coord = fy * v[1] / v[2] + cy
            vertices_2d.append([u, v_coord])

    if len(vertices_2d) < 3:
        return []

    vertices_2d = np.array(vertices_2d)
    xmin = int(np.floor(np.min(vertices_2d[:, 0])))
    ymin = int(np.floor(np.min(vertices_2d[:, 1])))
    xmax = int(np.ceil(np.max(vertices_2d[:, 0])))
    ymax = int(np.ceil(np.max(vertices_2d[:, 1])))

    return [(xmin, ymin, xmax, ymax)]


def get_camera_matrix(width: int, height: int, fov_h_deg: float) -> np.ndarray:
    """Calcula matriz intrínseca K a partir de FOV horizontal."""
    fov_h = np.deg2rad(fov_h_deg)
    fx = (width / 2) / np.tan(fov_h / 2)
    fy = fx  # píxeles cuadrados
    cx = width / 2
    cy = height / 2
    return np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float32)


def parse_gt_log(log_path: str, camera_matrix: np.ndarray) -> List[Dict[str, Any]]:
    """
    Parsea log JSONL de ground truth y genera anotaciones 2D por frame.
    """
    annotations = []

    with open(log_path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            frame_data = json.loads(line)

            frame_ann = {
                'timestamp': frame_data.get('timestamp', 0),
                'ros_timestamp': frame_data.get('ros_timestamp', 0),
                'objects': []
            }

            for model in frame_data.get('models', []):
                name = model.get('name', '')
                # Mapear a clase VisDrone
                visdrone_class = None
                for gazebo_name, vd_class in MODEL_TO_VISDRONE.items():
                    if gazebo_name in name:
                        visdrone_class = vd_class
                        break

                if visdrone_class is None:
                    continue  # Ignorar modelos no mapeados (edificios, suelo, etc.)

                class_id = CLASS_TO_ID[visdrone_class]

                # Proyectar bbox 3D a 2D
                bbox_3d = model.get('bbox_3d')
                if bbox_3d:
                    bboxes_2d = project_3d_bbox_to_2d(bbox_3d, camera_matrix, model.get('pose', {}))
                    for (xmin, ymin, xmax, ymax) in bboxes_2d:
                        # Filtrar bounding boxes fuera de imagen o muy pequeños
                        if xmax > xmin and ymax > ymin:
                            w = xmax - xmin
                            h = ymax - ymin
                            if w >= 5 and h >= 5:  # Mínimo 5x5 px
                                frame_ann['objects'].append({
                                    'class_id': class_id,
                                    'class_name': visdrone_class,
                                    'bbox': [xmin, ymin, xmax, ymax],
                                    'model_name': name
                                })

            annotations.append(frame_ann)

    return annotations


def save_yolo_format(annotations: List[Dict], output_dir: str, img_width: int, img_height: int):
    """Guarda anotaciones en formato YOLO (txt por frame)."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for i, frame_ann in enumerate(annotations):
        txt_path = Path(output_dir) / f"frame_{i:06d}.txt"
        with open(txt_path, 'w') as f:
            for obj in frame_ann['objects']:
                xmin, ymin, xmax, ymax = obj['bbox']
                # Convertir a formato YOLO normalizado (cx, cy, w, h)
                cx = (xmin + xmax) / 2 / img_width
                cy = (ymin + ymax) / 2 / img_height
                w = (xmax - xmin) / img_width
                h = (ymax - ymin) / img_height
                f.write(f"{obj['class_id']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def save_coco_format(annotations: List[Dict], output_path: str, img_width: int, img_height: int):
    """Guarda anotaciones en formato COCO JSON."""
    coco = {
        'images': [],
        'annotations': [],
        'categories': [{'id': i, 'name': name} for i, name in enumerate(VISDRONE_CLASSES)]
    }

    ann_id = 0
    for i, frame_ann in enumerate(annotations):
        image_id = i
        coco['images'].append({
            'id': image_id,
            'width': img_width,
            'height': img_height,
            'file_name': f"frame_{i:06d}.jpg",
            'timestamp': frame_ann['timestamp']
        })

        for obj in frame_ann['objects']:
            xmin, ymin, xmax, ymax = obj['bbox']
            w = xmax - xmin
            h = ymax - ymin
            coco['annotations'].append({
                'id': ann_id,
                'image_id': image_id,
                'category_id': obj['class_id'],
                'bbox': [xmin, ymin, w, h],
                'area': w * h,
                'iscrowd': 0
            })
            ann_id += 1

    with open(output_path, 'w') as f:
        json.dump(coco, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description='Project Gazebo logical_camera GT to 2D annotations')
    parser.add_argument('--log', required=True, help='Path to GT log JSONL')
    parser.add_argument('--output-dir', required=True, help='Output directory for annotations')
    parser.add_argument('--width', type=int, default=1280, help='Image width')
    parser.add_argument('--height', type=int, default=720, help='Image height')
    parser.add_argument('--fov', type=float, default=90.0, help='Camera horizontal FOV (degrees)')
    parser.add_argument('--format', choices=['yolo', 'coco', 'both'], default='both', help='Output format')
    args = parser.parse_args()

    camera_matrix = get_camera_matrix(args.width, args.height, args.fov)
    print(f"Camera matrix:\n{camera_matrix}")

    annotations = parse_gt_log(args.log, camera_matrix)
    print(f"Parsed {len(annotations)} frames with ground truth")

    # Estadísticas
    total_objects = sum(len(f['objects']) for f in annotations)
    class_counts = {}
    for f in annotations:
        for obj in f['objects']:
            class_counts[obj['class_name']] = class_counts.get(obj['class_name'], 0) + 1

    print(f"Total objects: {total_objects}")
    for cls, count in sorted(class_counts.items()):
        print(f"  {cls}: {count}")

    if args.format in ('yolo', 'both'):
        save_yolo_format(annotations, f"{args.output_dir}/yolo", args.width, args.height)
        print(f"YOLO format saved to {args.output_dir}/yolo/")

    if args.format in ('coco', 'both'):
        save_coco_format(annotations, f"{args.output_dir}/coco_annotations.json", args.width, args.height)
        print(f"COCO format saved to {args.output_dir}/coco_annotations.json")


if __name__ == '__main__':
    main()