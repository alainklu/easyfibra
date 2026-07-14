"""Client ZeroMQ per comandare il modulo avatar."""

from __future__ import annotations

import json
from typing import Any

import zmq

from modules.avatar.protocol import AvatarCommand, AvatarMessage


class AvatarClient:
    def __init__(self, address: str = "tcp://127.0.0.1:5555", timeout_ms: int = 5000) -> None:
        self.address = address
        self.timeout_ms = timeout_ms
        self._ctx = zmq.Context.instance()
        self._sock: zmq.Socket | None = None

    def connect(self) -> None:
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self._sock.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(self.address)

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close(0)
            self._sock = None

    def __enter__(self) -> "AvatarClient":
        self.connect()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def request(self, command: str | AvatarCommand, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._sock is None:
            self.connect()
        assert self._sock is not None
        cmd = command.value if isinstance(command, AvatarCommand) else command
        msg = AvatarMessage(command=cmd, payload=payload or {})
        self._sock.send_string(json.dumps(msg.to_dict()))
        raw = self._sock.recv_string()
        return json.loads(raw)

    def ping(self) -> dict[str, Any]:
        return self.request(AvatarCommand.PING)

    def create_from_photo(self, photo_path: str, identity_id: str) -> dict[str, Any]:
        return self.request(
            AvatarCommand.CREATE_FROM_PHOTO,
            {"photo_path": photo_path, "identity_id": identity_id},
        )

    def speak(self, audio_path: str) -> dict[str, Any]:
        return self.request(AvatarCommand.SPEAK_AUDIO, {"audio_path": audio_path})

    def set_expression(self, **kwargs: float) -> dict[str, Any]:
        return self.request(AvatarCommand.SET_EXPRESSION, kwargs)

    def set_gaze(self, **kwargs: float) -> dict[str, Any]:
        return self.request(AvatarCommand.SET_GAZE, kwargs)

    def drive_frame(self, image_path: str) -> dict[str, Any]:
        return self.request(AvatarCommand.DRIVE_FRAME, {"image_path": image_path})

    def on_biometric_match(self, face_crop_path: str, identity_id: str) -> dict[str, Any]:
        return self.create_from_photo(face_crop_path, identity_id)

    def on_tts_audio(self, audio_path: str) -> dict[str, Any]:
        return self.speak(audio_path)
