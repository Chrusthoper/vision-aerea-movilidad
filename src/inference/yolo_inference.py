"""YOLO inference module for real-time object detection."""

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO


# VisDrone class names (10 classes, matching training)
VISDRONE_CLASSES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]


@dataclass
class Detection:
    """Single detection result."""
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass
class InferenceResult:
    """Result of inference on a single frame."""
    detections: list[Detection]
    annotated_frame: np.ndarray
    inference_ms: float
    fps: float


class YOLOInference:
    """YOLOv8 inference wrapper with FPS/latency tracking."""

    def __init__(
        self,
        model_path: str = "/home/user/yolo26n.pt",
        conf_threshold: float = 0.25,
        device: str = "cpu",
        class_names: Optional[list[str]] = None,
    ):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.device = device
        self.class_names = class_names or VISDRONE_CLASSES
        self.model: Optional[YOLO] = None
        self._load_model()

        # FPS tracking
        self._frame_times: list[float] = []
        self._max_history = 30

    def _load_model(self) -> None:
        """Load YOLO model."""
        try:
            model = YOLO(self.model_path)
            # Normalize device string
            if self.device.isdigit():
                device_str = f"cuda:{self.device}"
            else:
                device_str = self.device
            model.to(device_str)
            # Warm-up inference
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            _ = model(dummy, conf=self.conf_threshold, verbose=False)
            self.model = model
        except Exception as e:
            raise RuntimeError(f"Failed to load model from {self.model_path}: {e}")

    def set_conf_threshold(self, conf: float) -> None:
        """Update confidence threshold at runtime."""
        self.conf_threshold = max(0.0, min(1.0, conf))

    def infer(self, frame: np.ndarray) -> InferenceResult:
        """Run inference on a single frame and return annotated result."""
        if self.model is None:
            raise RuntimeError("Model not loaded")

        start = time.perf_counter()

        results = self.model(frame, conf=self.conf_threshold, verbose=False)

        inference_ms = (time.perf_counter() - start) * 1000

        # Parse detections
        detections = []
        if results and len(results) > 0:
            r = results[0]
            if r.boxes is not None:
                boxes = r.boxes.xyxy.cpu().numpy().astype(int)
                confs = r.boxes.conf.cpu().numpy()
                clss = r.boxes.cls.cpu().numpy().astype(int)

                for box, conf, cls in zip(boxes, confs, clss):
                    x1, y1, x2, y2 = box
                    # Use custom class names if available, fallback to model names
                    if cls < len(self.class_names):
                        class_name = self.class_names[cls]
                    else:
                        class_name = self.model.names.get(cls, str(cls))
                    detections.append(Detection(
                        class_id=cls,
                        class_name=class_name,
                        confidence=float(conf),
                        bbox=(int(x1), int(y1), int(x2), int(y2)),
                    ))

        # Get annotated frame (YOLO's plot method)
        annotated = results[0].plot() if results else frame.copy()

        # Update FPS tracking
        now = time.perf_counter()
        self._frame_times.append(now)
        # Keep only recent frames
        cutoff = now - 1.0  # 1 second window
        self._frame_times = [t for t in self._frame_times if t > cutoff]
        fps = len(self._frame_times)

        return InferenceResult(
            detections=detections,
            annotated_frame=annotated,
            inference_ms=inference_ms,
            fps=fps,
        )

    def draw_osd(self, frame: np.ndarray, inference_ms: float, fps: float) -> np.ndarray:
        """Draw FPS and latency OSD on frame."""
        h, w = frame.shape[:2]
        osd_text = f"FPS: {fps:.1f} | Latency: {inference_ms:.1f}ms | Conf: {self.conf_threshold:.2f}"
        # Background rectangle
        cv2.rectangle(frame, (5, 5), (w - 5, 35), (0, 0, 0), -1)
        cv2.putText(
            frame,
            osd_text,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        return frame


def create_inference_engine(
    model_path: str = "/home/user/yolo26n.pt",
    conf_threshold: float = 0.25,
    device: str = "cpu",
    class_names: Optional[list[str]] = None,
) -> YOLOInference:
    """Factory function to create inference engine."""
    return YOLOInference(model_path=model_path, conf_threshold=conf_threshold, device=device, class_names=class_names)