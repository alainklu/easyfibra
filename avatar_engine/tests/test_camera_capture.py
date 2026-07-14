import numpy as np
import pytest

from avatar_engine.capture.camera_capture import CameraCapture, CameraError, assess_face_crop


def test_assess_face_crop_on_blank_image_finds_no_face():
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    quality = assess_face_crop(blank)
    assert quality.ok is False
    assert "nessun volto" in quality.reason


def test_camera_capture_read_before_open_raises():
    capture = CameraCapture()
    with pytest.raises(CameraError):
        capture.read()


def test_camera_capture_open_invalid_device_raises():
    capture = CameraCapture()
    capture.config = type(capture.config)(device_index=9999)
    with pytest.raises(CameraError):
        capture.open()
