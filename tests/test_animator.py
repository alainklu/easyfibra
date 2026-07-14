import time

from avatar_module.animation import Animator
from avatar_module.config import AnimationConfig


def make_animator(**overrides) -> Animator:
    config = AnimationConfig(face_tracking=False, idle_motion=False, **overrides)
    return Animator(config, tracker=None)


def test_expression_converges():
    animator = make_animator()
    animator.set_expression("happy")
    for _ in range(60):
        state = animator.update()
    assert state.blendshapes.get("mouthSmileLeft", 0.0) > 0.5
    assert state.expression == "happy"


def test_manual_head_pose_clamped():
    animator = make_animator()
    animator.set_head_pose(yaw=200.0, pitch=-100.0)
    for _ in range(120):
        state = animator.update()
    assert abs(state.head_pose.yaw) <= 35.0 + 1e-6
    assert abs(state.head_pose.pitch) <= 20.0 + 1e-6


def test_visemes_override_mouth_when_speaking():
    animator = make_animator()
    animator.set_expression("happy")
    for _ in range(30):
        animator.update()
    animator.set_visemes({"jawOpen": 0.9}, speaking=True)
    state = animator.update()
    assert state.speaking is True
    assert state.blendshapes["jawOpen"] == 0.9
    # Il sorriso (non canale bocca lip-sync) resta attivo.
    assert state.blendshapes.get("mouthSmileLeft", 0.0) > 0.4


def test_stale_visemes_stop_speaking():
    animator = make_animator()
    animator.set_visemes({"jawOpen": 0.9}, speaking=True)
    animator.update()
    now = time.monotonic() + 1.0  # oltre la finestra di freschezza (0.3 s)
    state = animator.update(now=now)
    assert state.speaking is False


def test_manual_gaze_and_reset():
    animator = make_animator()
    animator.set_gaze(0.8, -0.5)
    for _ in range(60):
        state = animator.update()
    assert state.gaze.x > 0.7
    assert state.gaze.y < -0.4
    animator.set_gaze(None, None)
    for _ in range(120):
        state = animator.update()
    assert abs(state.gaze.x) < 0.15  # torna verso il centro (no idle attivo)


def test_blink_fires_with_idle_motion():
    config = AnimationConfig(
        face_tracking=False, idle_motion=True, blink_interval_s=1.0
    )
    animator = Animator(config, tracker=None)
    animator._idle._next_blink = time.monotonic()  # forza il blink subito
    saw_blink = False
    for _ in range(30):
        state = animator.update()
        if state.blendshapes.get("eyeBlinkLeft", 0.0) > 0.3:
            saw_blink = True
            break
        time.sleep(0.01)
    assert saw_blink
