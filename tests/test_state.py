import pytest

from avatar_module.state import (
    BLENDSHAPE_NAMES,
    EXPRESSION_PRESETS,
    AvatarState,
    BlendShapes,
    GazeTarget,
    HeadPose,
)


def test_blendshapes_clamp_and_filter():
    shapes = BlendShapes({"jawOpen": 1.7, "eyeBlinkLeft": -0.3, "nonEsiste": 0.5})
    assert shapes["jawOpen"] == 1.0
    assert shapes["eyeBlinkLeft"] == 0.0
    assert "nonEsiste" not in shapes


def test_blendshapes_lerp_converges():
    current = BlendShapes({"jawOpen": 0.0})
    target = BlendShapes({"jawOpen": 1.0})
    for _ in range(50):
        current.lerp_towards(target, 0.3)
    assert current["jawOpen"] == pytest.approx(1.0, abs=1e-3)


def test_blendshapes_lerp_removes_near_zero():
    current = BlendShapes({"jawOpen": 0.5})
    target = BlendShapes()
    for _ in range(100):
        current.lerp_towards(target, 0.5)
    assert "jawOpen" not in current


def test_presets_are_valid_blendshapes():
    for name, weights in EXPRESSION_PRESETS.items():
        for shape_name, weight in weights.items():
            assert shape_name in BLENDSHAPE_NAMES, f"{name}: {shape_name}"
            assert 0.0 <= weight <= 1.0


def test_preset_unknown_raises():
    with pytest.raises(KeyError):
        BlendShapes.from_preset("inesistente")


def test_head_pose_clamp():
    pose = HeadPose(yaw=90, pitch=-50, roll=40)
    pose.clamp(max_yaw=35, max_pitch=20)
    assert pose.yaw == 35
    assert pose.pitch == -20
    assert pose.roll == 15


def test_snapshot_is_json_safe():
    import json

    state = AvatarState(
        blendshapes=BlendShapes({"jawOpen": 0.4}),
        head_pose=HeadPose(yaw=10),
        gaze=GazeTarget(x=0.5),
        speaking=True,
    )
    payload = json.dumps(state.snapshot())
    assert "jawOpen" in payload
