import time

import cv2
import numpy as np
import pytest

from modules.avatar.config import load_config
from modules.avatar.service import AvatarService
from orchestrator.avatar_client import AvatarClient


@pytest.fixture()
def running_service(tmp_path):
    cfg = load_config("configs/avatar.yaml")
    cfg.backend = "mock"
    cfg.identity_dir = str(tmp_path / "avatars")
    cfg.lipsync.backend = "mock"
    cfg.ipc.bind_address = "tcp://127.0.0.1:15555"
    cfg.ipc.pub_address = "tcp://127.0.0.1:15556"
    svc = AvatarService(cfg)
    svc.start(enable_display=False, enable_ipc=True)
    time.sleep(0.3)
    yield svc, cfg.ipc.bind_address
    svc.stop()
    time.sleep(0.2)


def test_zmq_ping_and_create(running_service, tmp_path):
    _, addr = running_service
    photo = tmp_path / "z.jpg"
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:] = (50, 70, 90)
    cv2.imwrite(str(photo), img)

    with AvatarClient(addr, timeout_ms=3000) as client:
        pong = client.ping()
        assert pong.get("ok") is True
        created = client.create_from_photo(str(photo), "zmq_user")
        assert created.get("ok") is True
        assert created["identity_id"] == "zmq_user"
