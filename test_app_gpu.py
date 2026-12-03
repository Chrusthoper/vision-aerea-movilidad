import cv2
import torch
import numpy as np
import time
import sys
sys.path.insert(0, "/home/christoper/vision-aerea-movilidad")
from src.inference.yolo_inference import YOLOInference

model = YOLOInference("runs/detect/runs/train/visdrone_yolov8n_full/weights/best.pt", device="0", conf_threshold=0.25)
print(f"Modelo cargado: {model.model_path}")
print(f"Clases: {model.class_names}")

# Test con imagen dummy
img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

# Warmup
for _ in range(5):
    _ = model.infer(img)

# Benchmark
times = []
for _ in range(50):
    start = time.perf_counter()
    result = model.infer(img)
    times.append((time.perf_counter() - start) * 1000)

avg_ms = sum(times) / len(times)
print(f"Latencia media: {avg_ms:.1f} ms ({1000/avg_ms:.0f} FPS)")
print(f"Detecciones ejemplo: {len(result.detections)}")

# Test con imagen real del test set
test_img_path = "/home/christoper/datasets/visdrone/VisDrone2019-DET-test-dev/images/0000006_00159_d_0000001.jpg"
if cv2.imread(test_img_path) is not None:
    img_real = cv2.imread(test_img_path)
    result = model.infer(img_real)
    print(f"Test imagen real: {len(result.detections)} detecciones")
    for d in result.detections[:5]:
        print(f"  {d.class_name}: {d.confidence:.3f} @ {d.bbox}")
else:
    print("Imagen test no encontrada, saltando test real")