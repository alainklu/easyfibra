import numpy as np

from modules.avatar.tracking.eye_tracker import EyeTracker


def test_eye_tracker_from_image():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    # Occhi chiari con pupille scure offset
    frame[60:90, 40:80] = 220
    frame[70:85, 55:65] = 10
    frame[60:90, 120:160] = 220
    frame[70:85, 145:155] = 10
    tracker = EyeTracker(smoothing=1.0)
    gaze = tracker.estimate_from_bgr(frame)
    assert -1.0 <= gaze.yaw <= 1.0
    assert 0.0 < gaze.left_open <= 1.0


def test_flame_eyeball_api():
    tracker = EyeTracker(smoothing=1.0)
    gaze = tracker.from_flame_eyeball([0.2, -0.1, 0.0], [0.2, -0.1, 0.0])
    assert abs(gaze.yaw - 0.2) < 1e-6
    assert abs(gaze.pitch - (-0.1)) < 1e-6
