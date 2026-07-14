import json
import time

import numpy as np
import pytest

zmq = pytest.importorskip("zmq")

from avatar_module.comm.server import CommServer
from avatar_module.config import CommConfig


@pytest.fixture
def server_and_config():
    # Porte effimere diverse da quelle di default per non collidere.
    config = CommConfig(
        command_bind="tcp://127.0.0.1:15590",
        event_bind="tcp://127.0.0.1:15591",
        audio_bind="tcp://127.0.0.1:15592",
    )
    server = CommServer(config)
    yield server, config
    server.stop()


def _request(config: CommConfig, payload: dict) -> dict:
    context = zmq.Context.instance()
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.RCVTIMEO, 5000)
    socket.setsockopt(zmq.LINGER, 0)
    socket.connect(config.command_bind.replace("*", "127.0.0.1"))
    try:
        socket.send(json.dumps(payload).encode())
        return json.loads(socket.recv().decode())
    finally:
        socket.close(0)


def test_command_dispatch_and_error(server_and_config):
    server, config = server_and_config
    server.register("ping", lambda args: {"pong": 42})
    server.start()
    time.sleep(0.2)

    reply = _request(config, {"cmd": "ping"})
    assert reply == {"ok": True, "pong": 42}

    reply = _request(config, {"cmd": "comando_finto"})
    assert reply["ok"] is False
    assert "sconosciuto" in reply["error"]


def test_handler_exception_returns_error(server_and_config):
    server, config = server_and_config

    def broken(args):
        raise RuntimeError("boom")

    server.register("get_state", broken)
    server.start()
    time.sleep(0.2)

    reply = _request(config, {"cmd": "get_state"})
    assert reply["ok"] is False
    assert "boom" in reply["error"]


def test_audio_frames_reach_handler(server_and_config):
    server, config = server_and_config
    received = []
    server.register_audio(lambda pcm, rate, final: received.append((pcm.size, rate, final)))
    server.start()
    time.sleep(0.2)

    context = zmq.Context.instance()
    push = context.socket(zmq.PUSH)
    push.connect(config.audio_bind)
    pcm = np.ones(160, dtype=np.int16).tobytes()
    header = json.dumps({"sample_rate": 16000, "dtype": "int16", "final": False}).encode()
    push.send_multipart([header, pcm])
    push.send_multipart([json.dumps({"sample_rate": 16000, "final": True}).encode(), b""])

    deadline = time.time() + 3
    while len(received) < 2 and time.time() < deadline:
        time.sleep(0.05)
    push.close(0)

    assert received[0] == (160, 16000, False)
    assert received[1][2] is True


def test_events_published(server_and_config):
    server, config = server_and_config
    server.start()

    context = zmq.Context.instance()
    sub = context.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"avatar_loaded")
    sub.setsockopt(zmq.RCVTIMEO, 3000)
    sub.connect(config.event_bind)
    time.sleep(0.3)  # attesa handshake SUB

    server.publish("avatar_loaded", {"avatar_id": "test"})
    topic, payload = sub.recv_multipart()
    sub.close(0)

    assert topic == b"avatar_loaded"
    assert json.loads(payload)["avatar_id"] == "test"
