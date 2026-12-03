"""Tests for inference module and app endpoints."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
from inference.yolo_inference import YOLOInference, create_inference_engine


class TestYOLOInference:
    """Tests for YOLOInference class."""

    @pytest.fixture(scope="class")
    def engine(cls) -> YOLOInference:
        """Create inference engine for testing."""
        return create_inference_engine()

    def test_model_loads(self, engine: YOLOInference):
        """Test that model loads successfully."""
        assert engine.model is not None
        assert hasattr(engine.model, "names")

    def test_inference_single_frame(self, engine: YOLOInference):
        """Test inference on a single dummy frame."""
        # Create a dummy frame (black image)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        result = engine.infer(frame)

        # Check result structure
        assert hasattr(result, "detections")
        assert hasattr(result, "annotated_frame")
        assert hasattr(result, "inference_ms")
        assert hasattr(result, "fps")

        # Check types
        assert isinstance(result.detections, list)
        assert isinstance(result.annotated_frame, np.ndarray)
        assert isinstance(result.inference_ms, float)
        assert isinstance(result.fps, (int, float))

        # Check annotated frame shape matches input
        assert result.annotated_frame.shape == frame.shape

        # Inference time should be reasonable (>0, <1000ms for single frame)
        assert result.inference_ms > 0
        assert result.inference_ms < 1000

    def test_inference_output_format(self, engine: YOLOInference):
        """Test that inference output has correct format."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = engine.infer(frame)

        # Each detection should have required fields
        for det in result.detections:
            assert hasattr(det, "class_id")
            assert hasattr(det, "class_name")
            assert hasattr(det, "confidence")
            assert hasattr(det, "bbox")

            assert isinstance(det.class_id, int)
            assert isinstance(det.class_name, str)
            assert isinstance(det.confidence, float)
            assert isinstance(det.bbox, tuple)
            assert len(det.bbox) == 4
            assert all(isinstance(v, int) for v in det.bbox)

            # Confidence should be in valid range
            assert 0.0 <= det.confidence <= 1.0

    def test_conf_threshold_adjustable(self, engine: YOLOInference):
        """Test that confidence threshold can be adjusted at runtime."""
        original_conf = engine.conf_threshold

        # Set new threshold
        engine.set_conf_threshold(0.5)
        assert engine.conf_threshold == 0.5

        # Set to edge values
        engine.set_conf_threshold(0.0)
        assert engine.conf_threshold == 0.0

        engine.set_conf_threshold(1.0)
        assert engine.conf_threshold == 1.0

        # Clamp out of range
        engine.set_conf_threshold(-0.1)
        assert engine.conf_threshold == 0.0

        engine.set_conf_threshold(1.5)
        assert engine.conf_threshold == 1.0

        # Restore
        engine.set_conf_threshold(original_conf)

    def test_osd_drawing(self, engine: YOLOInference):
        """Test OSD (FPS/latency) drawing on frame."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = engine.infer(frame)

        # Draw OSD
        annotated = engine.draw_osd(result.annotated_frame, result.inference_ms, result.fps)

        # Frame should be modified (not all zeros anymore)
        assert not np.all(annotated == 0)
        assert annotated.shape == frame.shape

    def test_no_detections_clean_frame(self, engine: YOLOInference):
        """Test that frame with no detections returns clean annotated frame."""
        # Pure black frame - unlikely to have detections
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = engine.infer(frame)

        # Should return valid frame even with no detections
        assert result.annotated_frame is not None
        assert result.annotated_frame.shape == frame.shape
        # Detections list may be empty
        assert isinstance(result.detections, list)


class TestAppEndpoints:
    """Basic tests for app structure (without running server)."""

    def test_main_module_imports(self):
        """Test that main module can be imported."""
        sys.path.insert(0, str(Path(__file__).parent.parent))
        import app.main
        assert hasattr(app.main, "app")
        assert app.main.app is not None

    def test_inference_module_imports(self):
        """Test that inference module can be imported."""
        from inference.yolo_inference import YOLOInference, create_inference_engine
        assert YOLOInference is not None
        assert create_inference_engine is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])