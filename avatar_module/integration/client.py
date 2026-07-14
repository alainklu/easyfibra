"""Client Python per l'orchestratore: incapsula il protocollo ZeroMQ.

Esempio:
    from avatar_module.integration import AvatarClient

    with AvatarClient() as avatar:
        avatar.generate_from_camera(avatar_id="cliente_042")
        avatar.set_expression("happy")
        avatar.speak_start()
        for chunk in tts.stream("Benvenuto!"):   # PCM int16
            avatar.send_audio(chunk, sample_rate=22050)
        avatar.speak_end()
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterator

import numpy as np

from avatar_module.comm import protocol


class AvatarError(RuntimeError):
    """Il modulo avatar ha rifiutato un comando."""


class AvatarClient:
    def __init__(
        self,
        command_addr: str = "tcp://127.0.0.1:5590",
        event_addr: str = "tcp://127.0.0.1:5591",
        audio_addr: str = "tcp://127.0.0.1:5592",
        timeout_s: float = 30.0,
    ):
        import zmq

        self._zmq = zmq
        self._context = zmq.Context.instance()
        self._timeout_ms = int(timeout_s * 1000)
        self._command_addr = command_addr
        self._event_addr = event_addr
        self._audio_addr = audio_addr
        self._cmd_socket = self._make_command_socket()
        self._audio_socket = self._context.socket(zmq.PUSH)
        self._audio_socket.connect(audio_addr)

    def _make_command_socket(self):
        socket = self._context.socket(self._zmq.REQ)
        socket.setsockopt(self._zmq.RCVTIMEO, self._timeout_ms)
        socket.setsockopt(self._zmq.SNDTIMEO, self._timeout_ms)
        socket.setsockopt(self._zmq.LINGER, 0)
        socket.connect(self._command_addr)
        return socket

    # -- Comandi -----------------------------------------------------------------

    def call(self, cmd: str, **args: Any) -> dict:
        try:
            self._cmd_socket.send(protocol.Command(cmd=cmd, args=args).to_bytes())
            reply = json.loads(self._cmd_socket.recv().decode("utf-8"))
        except self._zmq.error.Again:
            # REQ in stato inconsistente dopo timeout: va ricreato.
            self._cmd_socket.close(0)
            self._cmd_socket = self._make_command_socket()
            raise AvatarError(f"Timeout sul comando {cmd!r}") from None
        if not reply.get("ok"):
            raise AvatarError(reply.get("error", "errore sconosciuto"))
        return reply

    def ping(self) -> bool:
        return self.call("ping").get("ok", False)

    def get_state(self) -> dict:
        return self.call("get_state")["state"]

    def set_expression(self, name: str) -> None:
        self.call("set_expression", name=name)

    def set_blendshapes(self, values: dict[str, float]) -> None:
        self.call("set_blendshapes", values=values)

    def set_gaze(self, x: float | None, y: float | None) -> None:
        self.call("set_gaze", x=x, y=y)

    def set_head_pose(self, yaw: float | None, pitch: float | None, roll: float = 0.0) -> None:
        self.call("set_head_pose", yaw=yaw, pitch=pitch, roll=roll)

    def set_mirror_user(self, enabled: bool) -> None:
        self.call("set_mirror_user", enabled=enabled)

    def generate_from_image(self, image_path: str, avatar_id: str | None = None) -> dict:
        return self.call("generate_avatar", image_path=image_path, avatar_id=avatar_id)

    def generate_from_camera(self, avatar_id: str | None = None) -> dict:
        return self.call("generate_avatar", from_camera=True, avatar_id=avatar_id)

    def load_avatar(self, avatar_id: str) -> dict:
        return self.call("load_avatar", avatar_id=avatar_id)

    def shutdown_module(self) -> None:
        self.call("shutdown")

    # -- Audio (lip-sync real-time) --------------------------------------------------

    def speak_start(self, sample_rate: int = 16000) -> None:
        self.call("speak_start", sample_rate=sample_rate)

    def send_audio(self, pcm: bytes | np.ndarray, sample_rate: int, final: bool = False) -> None:
        if isinstance(pcm, np.ndarray):
            dtype = "float32" if pcm.dtype == np.float32 else "int16"
            payload = pcm.astype(pcm.dtype).tobytes()
        else:
            dtype = "int16"
            payload = pcm
        self._audio_socket.send_multipart(
            protocol.make_audio_frame(payload, sample_rate, dtype=dtype, final=final)
        )

    def speak_end(self) -> None:
        self.call("speak_end")

    # -- Eventi ------------------------------------------------------------------------

    def events(
        self, topics: list[str] | None = None
    ) -> Iterator[tuple[str, dict]]:
        """Generatore bloccante degli eventi pubblicati dal modulo.

        Esempio: for name, data in client.events(["person_detected"]):
        """
        socket = self._context.socket(self._zmq.SUB)
        socket.connect(self._event_addr)
        for topic in topics or [""]:
            socket.setsockopt(self._zmq.SUBSCRIBE, topic.encode())
        try:
            while True:
                topic, payload = socket.recv_multipart()
                yield topic.decode(), json.loads(payload.decode("utf-8"))
        finally:
            socket.close(0)

    def on_event(self, topics: list[str], callback: Callable[[str, dict], None]):
        """Sottoscrive gli eventi in un thread separato; ritorna il thread."""
        import threading

        def loop() -> None:
            for name, data in self.events(topics):
                callback(name, data)

        thread = threading.Thread(target=loop, name="avatar-events", daemon=True)
        thread.start()
        return thread

    # -- Context manager ------------------------------------------------------------------

    def close(self) -> None:
        self._cmd_socket.close(0)
        self._audio_socket.close(0)

    def __enter__(self) -> "AvatarClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
