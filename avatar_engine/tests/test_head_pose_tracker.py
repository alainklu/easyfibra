import numpy as np
import pytest

from avatar_engine.animation.head_pose_tracker import FollowController, HeadPose, estimate_head_pose_from_landmarks
from avatar_engine.config import AnimationConfig


def _frontal_landmarks():
    """Landmark sintetici di un volto perfettamente frontale, centrato."""

    return {
        "left_eye": np.array([100.0, 100.0]),
        "right_eye": np.array([200.0, 100.0]),
        "nose": np.array([150.0, 130.0]),
        "chin": np.array([150.0, 200.0]),
        "forehead": np.array([150.0, 60.0]),
    }


def test_estimate_head_pose_frontal_face_is_near_neutral():
    pts = _frontal_landmarks()
    pose = estimate_head_pose_from_landmarks(pts, frame_width=640)
    assert abs(pose.yaw_deg) < 1.0
    assert abs(pose.pitch_deg) < 1.0
    assert abs(pose.roll_deg) < 1.0


def test_estimate_head_pose_yaw_left_when_nose_shifted_right_of_eye_center():
    pts = _frontal_landmarks()
    pts["nose"] = pts["nose"] + np.array([30.0, 0.0])
    pose = estimate_head_pose_from_landmarks(pts, frame_width=640)
    assert pose.yaw_deg > 5.0


def test_estimate_head_pose_roll_from_tilted_eyeline():
    pts = _frontal_landmarks()
    pts["right_eye"] = pts["right_eye"] + np.array([0.0, 20.0])  # occhio destro piu' in basso -> roll
    pose = estimate_head_pose_from_landmarks(pts, frame_width=640)
    assert pose.roll_deg > 5.0


def test_estimate_head_pose_pitch_up_when_nose_above_vertical_center():
    pts = _frontal_landmarks()
    pts["nose"] = pts["nose"] - np.array([0.0, 30.0])
    pose = estimate_head_pose_from_landmarks(pts, frame_width=640)
    assert pose.pitch_deg < -5.0


def test_follow_controller_clamps_to_configured_max_angles():
    config = AnimationConfig(max_yaw_deg=20.0, max_pitch_deg=10.0, max_roll_deg=5.0, smoothing_beta=5.0)
    controller = FollowController(config)
    t = 0.0
    pose = HeadPose(yaw_deg=90.0, pitch_deg=90.0, roll_deg=90.0)
    result = None
    for _ in range(200):
        result = controller.update(pose, t)
        t += 1.0 / 60.0
    assert result.yaw_deg <= 20.0 + 1e-6
    assert result.pitch_deg <= 10.0 + 1e-6
    assert result.roll_deg <= 5.0 + 1e-6


def test_follow_controller_returns_to_neutral_when_no_target():
    config = AnimationConfig(smoothing_beta=5.0, smoothing_min_cutoff=5.0)
    controller = FollowController(config)
    t = 0.0
    pose = HeadPose(yaw_deg=30.0, pitch_deg=15.0, roll_deg=5.0)
    for _ in range(120):
        controller.update(pose, t)
        t += 1.0 / 60.0

    result = None
    for _ in range(200):
        result = controller.update(None, t)
        t += 1.0 / 60.0
    assert abs(result.yaw_deg) < 1.0
    assert abs(result.pitch_deg) < 1.0
    assert abs(result.roll_deg) < 1.0


def test_follow_controller_disabled_ignores_target():
    config = AnimationConfig(follow_enabled=False)
    controller = FollowController(config)
    result = controller.update(HeadPose(yaw_deg=40.0, pitch_deg=20.0, roll_deg=10.0), 0.0)
    assert result.yaw_deg == pytest.approx(0.0, abs=1e-6)
    assert result.pitch_deg == pytest.approx(0.0, abs=1e-6)
    assert result.roll_deg == pytest.approx(0.0, abs=1e-6)


def test_follow_controller_reset_clears_filter_state():
    controller = FollowController()
    controller.update(HeadPose(30.0, 10.0, 5.0), 0.0)
    controller.reset()
    result = controller.update(HeadPose(2.0, 1.0, 0.5), 0.0)
    # dopo il reset il primo update deve passare quasi invariato (nessuna inerzia residua)
    assert result.yaw_deg == pytest.approx(2.0, abs=0.5)
