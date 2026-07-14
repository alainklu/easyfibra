import numpy as np
import pytest

from avatar_engine.animation.eye_tracker import GazeController, GazeTarget, estimate_gaze_from_landmarks
from avatar_engine.config import AnimationConfig


def _landmarks_with_iris_offset(dx: float, dy: float) -> np.ndarray:
    """Costruisce 478 landmark sintetici con l'iride centrata + un offset (dx, dy)."""

    points = np.zeros((478, 2))
    left_corners = (33, 133)
    right_corners = (362, 263)
    points[left_corners[0]] = [80.0, 100.0]
    points[left_corners[1]] = [120.0, 100.0]
    points[right_corners[0]] = [180.0, 100.0]
    points[right_corners[1]] = [220.0, 100.0]

    left_center = (points[left_corners[0]] + points[left_corners[1]]) / 2.0
    right_center = (points[right_corners[0]] + points[right_corners[1]]) / 2.0
    for idx in (468, 469, 470, 471):
        points[idx] = left_center + [dx, dy]
    for idx in (473, 474, 475, 476):
        points[idx] = right_center + [dx, dy]
    return points


def test_estimate_gaze_centered_iris_is_near_zero():
    points = _landmarks_with_iris_offset(0.0, 0.0)
    gaze = estimate_gaze_from_landmarks(points)
    assert abs(gaze.x) < 1e-6
    assert abs(gaze.y) < 1e-6


def test_estimate_gaze_iris_shifted_right_gives_positive_x():
    points = _landmarks_with_iris_offset(10.0, 0.0)
    gaze = estimate_gaze_from_landmarks(points)
    assert gaze.x > 0.3


def test_estimate_gaze_iris_shifted_down_gives_positive_y():
    points = _landmarks_with_iris_offset(0.0, 5.0)
    gaze = estimate_gaze_from_landmarks(points)
    assert gaze.y > 0.3


def test_estimate_gaze_is_clamped_to_unit_range():
    points = _landmarks_with_iris_offset(1000.0, 1000.0)
    gaze = estimate_gaze_from_landmarks(points)
    assert gaze.x == 1.0
    assert gaze.y == 1.0


def test_gaze_controller_disabled_returns_zero():
    controller = GazeController(AnimationConfig(gaze_tracking_enabled=False))
    result = controller.update(GazeTarget(0.8, 0.8), 0.0)
    assert result.x == pytest.approx(0.0, abs=1e-6)
    assert result.y == pytest.approx(0.0, abs=1e-6)


def test_gaze_controller_tracks_target_towards_point():
    controller = GazeController(AnimationConfig(smoothing_beta=5.0, smoothing_min_cutoff=5.0))
    t = 0.0
    result = None
    for _ in range(120):
        result = controller.update_towards_point((0.6, -0.4), t)
        t += 1.0 / 60.0
    assert result.x == pytest.approx(0.6, abs=0.1)
    assert result.y == pytest.approx(-0.4, abs=0.1)


def test_gaze_controller_reset_clears_state():
    controller = GazeController()
    controller.update(GazeTarget(0.9, 0.9), 0.0)
    controller.reset()
    result = controller.update(GazeTarget(0.1, -0.1), 0.0)
    assert result.x == pytest.approx(0.1, abs=1e-6)
    assert result.y == pytest.approx(-0.1, abs=1e-6)
