import struct
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest

from modules.avatar.config import load_config
from modules.avatar.protocol import AvatarCommand, AvatarMessage
from modules.avatar.service import AvatarService


@pytest.fixture()
def service(tmp_path):
    cfg = load_config("configs/avatar.yaml")
    cfg.backend = "mock"
    cfg.identity_dir = str(tmp_path / "avatars")
    cfg.lipsync.backend = "mock"
    svc = AvatarService(cfg)
    svc.start(enable_display=False, enable_ipc=False)
    yield svc
    svc.stop()


def _write_face(path: Path) -> None:
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[:] = (30, 50, 80)
    cv2.circle(img, (128, 120), 80, (190, 170, 150), -1)
    cv2.imwrite(str(path), img)


def _write_wav(path: Path, seconds: float = 0.4) -> None:
    rate = 16000
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        for _ in range(int(rate * seconds)):
            wf.writeframes(struct.pack("<h", 0))


def test_create_avatar_from_photo(service, tmp_path):
    photo = tmp_path / "cliente.jpg"
    _write_face(photo)
    result = service.create_from_photo(str(photo), "cliente_1")
    assert result["identity_id"] == "cliente_1"
    assert (Path(service.config.identity_dir) / "cliente_1" / "source.jpg").is_file()


def test_biometric_hook_and_lipsync(service, tmp_path):
    photo = tmp_path / "bio.jpg"
    audio = tmp_path / "tts.wav"
    _write_face(photo)
    _write_wav(audio)
    created = service.on_biometric_match(str(photo), "bio_42")
    assert created["identity_id"] == "bio_42"
    spoken = service.speak(str(audio))
    assert spoken["speaking"] is True
    assert Path(spoken["video_path"]).is_file()


def test_expression_and_gaze_commands(service, tmp_path):
    photo = tmp_path / "e.jpg"
    _write_face(photo)
    service.create_from_photo(str(photo), "e1")
    expr = service.handle_message(
        AvatarMessage(
            command=AvatarCommand.SET_EXPRESSION.value,
            payload={"smile": 0.8, "jaw_open": 0.2},
        )
    )
    assert expr["expression"]["smile"] > 0.0
    gaze = service.handle_message(
        AvatarMessage(
            command=AvatarCommand.SET_GAZE.value,
            payload={"yaw": 0.2, "pitch": -0.1},
        )
    )
    assert "yaw" in gaze["gaze"]


def test_drive_frame(service, tmp_path):
    photo = tmp_path / "d.jpg"
    _write_face(photo)
    service.create_from_photo(str(photo), "d1")
    out = service.handle_message(
        AvatarMessage(
            command=AvatarCommand.DRIVE_FRAME.value,
            payload={"image_path": str(photo)},
        )
    )
    assert "expression" in out
    assert "gaze" in out


def test_render_produces_frame(service, tmp_path):
    photo = tmp_path / "r.jpg"
    _write_face(photo)
    service.create_from_photo(str(photo), "r1")
    frame = service.backend.render()
    assert frame.image.ndim == 3
    assert frame.image.shape[0] == service.config.render_height
