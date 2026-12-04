#!/usr/bin/env python3
"""
FastAPI + MJPEG streaming with YOLOv8 inference.

Usage:
    python app/main.py --source 0
    python app/main.py --source /path/to/video.mp4
    python app/main.py --source rtsp://...

Endpoints:
    GET /          - HTML viewer page
    GET /stream    - MJPEG stream (query: ?conf=0.25)
    GET /health    - Health check
"""

import argparse
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import uvicorn
from fastapi import FastAPI, Query, Response
from fastapi.responses import HTMLResponse, StreamingResponse

# Add src to path for inference module
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from inference.yolo_inference import YOLOInference, create_inference_engine, VISDRONE_CLASSES


# ─── Global state ─────────────────────────────────────────────────────
inference_engine: Optional[YOLOInference] = None
video_source: str = "0"
cap: Optional[cv2.VideoCapture] = None


# ─── Lifespan ─────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global inference_engine, cap
    # Startup
    print(f"Loading YOLO model...")
    # Default to trained VisDrone model if available, else COCO base
    import os
    default_model = "/home/user/yolo26n.pt"
    trained_model = "runs/detect/runs/train/visdrone_yolov8n_full/weights/best.pt"
    model_path = trained_model if os.path.exists(trained_model) else default_model
    print(f"Using model: {model_path}")
    inference_engine = create_inference_engine(
        model_path=model_path,
        class_names=VISDRONE_CLASSES,
        device="cpu" if not os.path.exists(trained_model) else "0",
    )
    print(f"Opening video source: {video_source}")
    cap = open_video_source(video_source)
    if cap is None:
        print(f"WARNING: Could not open video source '{video_source}'", file=sys.stderr)
    yield
    # Shutdown
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    print("Resources released.")


def open_video_source(source: str) -> Optional[cv2.VideoCapture]:
    """Open video capture from camera index, file, or RTSP stream."""
    try:
        # Try as integer (camera index)
        idx = int(source)
        cap = cv2.VideoCapture(idx)
    except ValueError:
        # Treat as file path or URL
        cap = cv2.VideoCapture(source)

    if not cap or not cap.isOpened():
        return None

    # Set buffer size to reduce latency
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# ─── FastAPI App ──────────────────────────────────────────────────────
app = FastAPI(
    title="YOLOv8 MJPEG Stream - VisDrone",
    description="Real-time aerial object detection with MJPEG streaming",
    version="1.0.0",
    lifespan=lifespan,
)


# ─── MJPEG Generator ──────────────────────────────────────────────────
def generate_mjpeg(conf: float = 0.25):
    """Generate MJPEG frames with YOLO inference overlay."""
    global cap, inference_engine

    if cap is None or not cap.isOpened():
        # Yield error frame
        error_frame = create_error_frame("Video source unavailable")
        yield error_frame
        return

    if inference_engine is None:
        error_frame = create_error_frame("Model not loaded")
        yield error_frame
        return

    # Update confidence threshold
    inference_engine.set_conf_threshold(conf)

    consecutive_failures = 0
    max_failures = 30

    while True:
        ret, frame = cap.read()

        if not ret:
            consecutive_failures += 1
            if consecutive_failures >= max_failures:
                error_frame = create_error_frame("Stream ended or camera disconnected")
                yield error_frame
                break
            time.sleep(0.01)
            continue

        consecutive_failures = 0

        try:
            result = inference_engine.infer(frame)

            # Draw OSD (FPS, latency, conf)
            annotated = inference_engine.draw_osd(
                result.annotated_frame,
                result.inference_ms,
                result.fps,
            )

            # Encode as JPEG
            _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                + jpeg.tobytes() + b"\r\n"
            )

        except Exception as e:
            print(f"Inference error: {e}", file=sys.stderr)
            error_frame = create_error_frame(f"Inference error: {e}")
            yield error_frame
            time.sleep(0.1)


def create_error_frame(message: str) -> bytes:
    """Create an error frame with message."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(
        frame,
        message,
        (50, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return (
        b"--frame\r\n"
        b"Content-Type: image/jpeg\r\n"
        b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
        + jpeg.tobytes() + b"\r\n"
    )


# Need numpy for error frame
import numpy as np


# ─── Routes ───────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index():
    """HTML viewer page."""
    return """
<!DOCTYPE html>
<html>
<head>
    <title>YOLOv8 VisDrone MJPEG Stream</title>
    <style>
        body { font-family: sans-serif; background: #1a1a1a; color: #eee; margin: 20px; }
        h1 { color: #4ade80; }
        .controls { margin: 20px 0; }
        label { margin-right: 15px; }
        input[type=range] { vertical-align: middle; width: 200px; }
        #conf-value { font-weight: bold; color: #4ade80; }
        img { max-width: 100%; border: 2px solid #4ade80; border-radius: 8px; background: #000; }
        .status { padding: 10px; background: #333; border-radius: 4px; margin-top: 10px; }
        .classes { margin-top: 20px; font-size: 0.9em; color: #aaa; }
    </style>
</head>
<body>
    <h1>YOLOv8 VisDrone Real-time Detection</h1>
    <p>Aerial mobility: pedestrian, bicycle, car, van, truck, bus, motor, tricycle, awning-tricycle, people</p>
    <div class="controls">
        <label>
            Confidence Threshold:
            <input type="range" id="conf-slider" min="0" max="1" step="0.01" value="0.25"
                   oninput="updateConf(this.value)">
            <span id="conf-value">0.25</span>
        </label>
    </div>
    <img id="stream" src="/stream?conf=0.25" alt="MJPEG Stream">
    <div class="status" id="status">Connecting...</div>

    <script>
        const img = document.getElementById('stream');
        const status = document.getElementById('status');
        const slider = document.getElementById('conf-slider');
        const confValue = document.getElementById('conf-value');

        let currentConf = 0.25;

        function updateConf(val) {
            currentConf = parseFloat(val);
            confValue.textContent = currentConf.toFixed(2);
            img.src = `/stream?conf=${currentConf}`;
        }

        img.onload = () => status.textContent = 'Streaming...';
        img.onerror = () => status.textContent = 'Stream error - check camera/model';
    </script>
</body>
</html>
"""


@app.get("/stream")
async def stream(conf: float = Query(0.25, ge=0.0, le=1.0, description="Confidence threshold")):
    """MJPEG stream endpoint with adjustable confidence."""
    return StreamingResponse(
        generate_mjpeg(conf),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/health")
async def health():
    """Health check endpoint."""
    global cap, inference_engine
    return {
        "status": "ok" if (cap and cap.isOpened() and inference_engine) else "degraded",
        "camera": "connected" if (cap and cap.isOpened()) else "disconnected",
        "model": "loaded" if inference_engine else "not loaded",
    }


# ─── CLI Entry Point ──────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLOv8 VisDrone MJPEG Streaming Server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Video source: camera index (0), file path, or RTSP URL",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind",
    )
    parser.add_argument(
        "--model",
        default="runs/detect/runs/train/visdrone_yolov8n_full/weights/best.pt",
        help="Path to YOLO model weights",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Default confidence threshold",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    video_source = args.source

    print(f"Starting server on http://{args.host}:{args.port}")
    print(f"Video source: {video_source}")
    print(f"Model: {args.model}")
    print(f"Default conf: {args.conf}")
    print("Press Ctrl+C to stop")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")