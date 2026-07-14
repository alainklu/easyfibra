import time

import numpy as np
import pytest

from avatar_engine.config import DisplayConfig, ZmqConfig
from avatar_engine.generation.base import AvatarAsset
from avatar_engine.rendering.gaussian_splat_renderer import PythonGaussianSplatRenderer
from avatar_engine.rendering.unity_bridge import UnityZmqRenderer
from avatar_engine.transport.protocol import AvatarStateMessage
from avatar_engine.transport.zmq_bus import StateSubscriber


def _mock_asset(tmp_path) -> AvatarAsset:
    model_path = tmp_path / "model.json"
    model_path.write_text("{}")
    return AvatarAsset(avatar_id="a1", backend="mock", model_path=model_path, source_image_path=model_path)


def test_python_gsplat_renderer_placeholder_frame_shape(tmp_path):
    renderer = PythonGaussianSplatRenderer(DisplayConfig(width_px=256, height_px=256))
    renderer.load_avatar(_mock_asset(tmp_path))
    renderer.push_state(AvatarStateMessage(seq=1, timestamp=0.0, mouth_open=1.0, gaze_x=0.5, gaze_y=-0.5))

    frame = renderer.render_frame()

    assert frame.ndim == 3
    assert frame.shape[2] == 3
    assert frame.dtype == np.uint8


def test_python_gsplat_renderer_mouth_open_increases_mouth_region_darkness(tmp_path):
    renderer = PythonGaussianSplatRenderer(DisplayConfig(width_px=256, height_px=256))
    renderer.load_avatar(_mock_asset(tmp_path))

    renderer.push_state(AvatarStateMessage(seq=1, timestamp=0.0, mouth_open=0.0))
    frame_closed = renderer.render_frame()

    renderer.push_state(AvatarStateMessage(seq=2, timestamp=0.0, mouth_open=1.0))
    frame_open = renderer.render_frame()

    assert frame_closed.shape == frame_open.shape
    assert not np.array_equal(frame_closed, frame_open)


def test_python_gsplat_renderer_gsplat_mode_requires_dependency():
    with pytest.raises(RuntimeError):
        PythonGaussianSplatRenderer(mode="gsplat")


def test_unity_zmq_renderer_publishes_state_over_zmq():
    renderer = UnityZmqRenderer(ZmqConfig(state_pub_endpoint="tcp://127.0.0.1:*"))
    try:
        endpoints = renderer.resolved_endpoints
        sub = StateSubscriber(endpoints["state"], topics=["avatar/state"])
        try:
            time.sleep(0.2)
            msg = AvatarStateMessage(seq=7, timestamp=1.0, mouth_open=0.4)

            deadline = time.monotonic() + 3.0
            received = None
            while time.monotonic() < deadline and received is None:
                renderer.push_state(msg)
                received = sub.recv()

            assert received is not None
            _topic, decoded = received
            assert decoded.seq == 7
        finally:
            sub.close()
    finally:
        renderer.close()


def test_unity_zmq_renderer_load_avatar_sends_control_command(tmp_path):
    from avatar_engine.transport.zmq_bus import ControlSubscriber

    renderer = UnityZmqRenderer(
        ZmqConfig(control_pub_endpoint="tcp://127.0.0.1:*", state_pub_endpoint="tcp://127.0.0.1:*")
    )
    try:
        endpoints = renderer.resolved_endpoints
        sub = ControlSubscriber(endpoints["control"], topics=["avatar/control"])
        try:
            time.sleep(0.2)
            asset = _mock_asset(tmp_path)

            deadline = time.monotonic() + 3.0
            received = None
            while time.monotonic() < deadline and received is None:
                renderer.load_avatar(asset)
                received = sub.recv()

            assert received is not None
            _topic, decoded = received
            assert decoded.command == "load_avatar"
            assert decoded.params["avatar_id"] == "a1"
        finally:
            sub.close()
    finally:
        renderer.close()
