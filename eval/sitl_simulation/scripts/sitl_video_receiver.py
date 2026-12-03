#!/usr/bin/env python3
"""
sitl_video_receiver.py — Receptor GStreamer UDP (host) → OpenCV frames → YOLOInference → FastAPI MJPEG
Ejecutar en host (lab-ubuntu) FUERA del contenedor.
"""
import cv2
import numpy as np
import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstApp', '1.0')
from gi.repository import Gst, GstApp, GLib
import threading
import queue
import time
import signal
import sys
import os

# Añadir path del proyecto para importar YOLOInference
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from src.inference.yolo_inference import YOLOInference
except ImportError as e:
    print(f"Error importing YOLOInference: {e}")
    print("Run from project root or set PYTHONPATH")
    sys.exit(1)


class SitlVideoReceiver:
    def __init__(self, port=5600, model_path='best.pt', device='cuda:0', conf=0.25, iou=0.45):
        self.port = port
        self.model_path = model_path
        self.device = device
        self.frame_queue = queue.Queue(maxsize=2)
        self.running = False
        self.latest_frame = None
        self.latest_detections = []
        self.frame_count = 0
        self.inference_count = 0
        self.start_time = time.time()

        # Inicializar YOLO
        print(f"Loading YOLO model: {model_path} on {device}")
        self.inference = YOLOInference(
            model_path=model_path,
            device=device,
            conf=conf,
            iou=iou,
            imgsz=640
        )
        print(f"Model loaded. Classes: {self.inference.class_names}")

        # Pipeline GStreamer: udpsrc → rtph264depay → h264parse → avdec_h264 → videoconvert → appsink
        pipeline_str = (
            f"udpsrc port={port} "
            f"caps=application/x-rtp,media=video,clock-rate=90000,encoding-name=H264,payload=96 "
            f"! rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! video/x-raw,format=BGR "
            f"! appsink name=sink emit-signals=true max-buffers=1 drop=true sync=false"
        )

        Gst.init(None)
        self.pipeline = Gst.parse_launch(pipeline_str)
        self.appsink = self.pipeline.get_by_name('sink')
        self.appsink.connect('new-sample', self.on_new_sample)

        # Bus para errores
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect('message', self.on_bus_message)

        print(f"GStreamer receiver listening on UDP port {port}")

    def on_bus_message(self, bus, message):
        if message.type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            print(f"GStreamer error: {err}, debug: {debug}")
        elif message.type == Gst.MessageType.WARNING:
            err, debug = message.parse_warning()
            print(f"GStreamer warning: {err}, debug: {debug}")
        elif message.type == Gst.MessageType.EOS:
            print("GStreamer EOS received")

    def on_new_sample(self, sink):
        sample = sink.emit('pull-sample')
        if sample is None:
            return Gst.FlowReturn.ERROR

        buf = sample.get_buffer()
        caps = sample.get_caps()
        if caps is None:
            return Gst.FlowReturn.ERROR

        struct = caps.get_structure(0)
        width = struct.get_value('width')
        height = struct.get_value('height')

        ok, map_info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.ERROR

        try:
            # Convertir a numpy array
            frame = np.frombuffer(map_info.data, dtype=np.uint8).reshape((height, width, 3))
            buf.unmap(map_info)

            # Inferencia YOLO
            detections = self.inference.infer(frame)
            self.inference_count += 1

            # Dibujar detecciones
            annotated = self.draw_detections(frame.copy(), detections)

            # Métricas
            self.frame_count += 1
            elapsed = time.time() - self.start_time
            if self.frame_count % 30 == 0:
                fps_recv = self.frame_count / elapsed
                fps_inf = self.inference_count / elapsed
                print(f"Frames: {self.frame_count} | Recv FPS: {fps_recv:.1f} | Inf FPS: {fps_inf:.1f} | Dets: {len(detections)}")

            # Pushear a queue (no bloquear)
            try:
                self.frame_queue.put_nowait((annotated, detections))
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()  # Dropar frame antiguo
                    self.frame_queue.put_nowait((annotated, detections))
                except queue.Empty:
                    pass

        except Exception as e:
            print(f"Error processing frame: {e}")
            buf.unmap(map_info)

        return Gst.FlowReturn.OK

    def draw_detections(self, frame, detections):
        for det in detections:
            x1, y1, x2, y2 = map(int, det.xyxy)
            conf = det.conf
            cls_id = det.cls
            class_name = self.inference.class_names.get(cls_id, f"class_{cls_id}")
            label = f"{class_name} {conf:.2f}"

            # Color por clase
            colors = {
                'car': (0, 255, 0),
                'bus': (255, 0, 0),
                'truck': (0, 0, 255),
                'van': (255, 255, 0),
                'motor': (255, 0, 255),
                'pedestrian': (0, 255, 255),
                'people': (128, 128, 255),
                'bicycle': (255, 128, 0),
                'tricycle': (128, 0, 128),
                'awning-tricycle': (0, 128, 128),
            }
            color = colors.get(class_name, (255, 255, 255))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Overlay info
        elapsed = time.time() - self.start_time
        fps = self.frame_count / elapsed if elapsed > 0 else 0
        cv2.putText(frame, f"FPS: {fps:.1f} | Dets: {len(detections)}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        return frame

    def start(self):
        self.running = True
        ret = self.pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Failed to start GStreamer pipeline")

    def get_latest_frame(self):
        """Obtener último frame anotado + detecciones (no bloqueante)"""
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None, []

    def get_latest_annotated(self):
        """Solo frame anotado (para FastAPI MJPEG)"""
        frame, _ = self.get_latest_frame()
        return frame

    def stop(self):
        self.running = False
        self.pipeline.set_state(Gst.State.NULL)


# === Integración con FastAPI ===
class SitlVideoSource:
    """
    Fuente de vídeo compatible con app/main.py para endpoint /stream.
    Reemplaza cv2.VideoCapture cuando VIDEO_SOURCE=sitl.
    """
    def __init__(self, port=5600, model_path='best.pt', device='cuda:0'):
        self.receiver = SitlVideoReceiver(port=port, model_path=model_path, device=device)

    def start(self):
        self.receiver.start()

    def read(self):
        """Compatible con cv2.VideoCapture.read() -> (ret, frame)"""
        frame = self.receiver.get_latest_annotated()
        if frame is not None:
            return True, frame
        return False, None

    def release(self):
        self.receiver.stop()

    def isOpened(self):
        return self.receiver.running

    def get(self, prop):
        """Compatible con cv2.VideoCapture.get()"""
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 1280
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 720
        elif prop == cv2.CAP_PROP_FPS:
            return 30
        return 0


def main():
    import argparse
    parser = argparse.ArgumentParser(description='SITL Video Receiver + YOLO Inference')
    parser.add_argument('--port', type=int, default=5600, help='UDP port for GStreamer stream')
    parser.add_argument('--model', default='best.pt', help='Path to YOLO model')
    parser.add_argument('--device', default='cuda:0', help='Inference device (cuda:0, cpu)')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='IoU threshold')
    parser.add_argument('--display', action='store_true', help='Show OpenCV window')
    args = parser.parse_args()

    receiver = SitlVideoReceiver(
        port=args.port,
        model_path=args.model,
        device=args.device,
        conf=args.conf,
        iou=args.iou
    )

    def signal_handler(sig, frame):
        print("\nShutting down...")
        receiver.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    receiver.start()

    if args.display:
        cv2.namedWindow('SITL YOLO', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('SITL YOLO', 1280, 720)

    try:
        while True:
            frame, detections = receiver.get_latest_frame()
            if frame is not None and args.display:
                cv2.imshow('SITL YOLO', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        receiver.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()