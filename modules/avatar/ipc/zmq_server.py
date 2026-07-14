"""Server ZeroMQ REP + PUB per comandi/eventi avatar.

Pattern:
- REP su `bind_address` — comandi sincroni dall'orchestratore
- PUB su `pub_address` — eventi asincroni (frame, speech, errori)
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from typing import Any

import zmq

from modules.avatar.config import IpcSettings
from modules.avatar.protocol import AvatarEventMessage, AvatarMessage

logger = logging.getLogger(__name__)

Handler = Callable[[AvatarMessage], dict[str, Any]]


class AvatarZmqServer:
    def __init__(self, settings: IpcSettings, handler: Handler) -> None:
        self.settings = settings
        self.handler = handler
        self._ctx = zmq.Context.instance()
        self._rep: zmq.Socket | None = None
        self._pub: zmq.Socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        self._rep = self._ctx.socket(zmq.REP)
        self._rep.bind(self.settings.bind_address)
        self._rep.setsockopt(zmq.RCVTIMEO, 500)
        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.bind(self.settings.pub_address)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="avatar-zmq", daemon=True)
        self._thread.start()
        logger.info(
            "Avatar ZMQ REP=%s PUB=%s",
            self.settings.bind_address,
            self.settings.pub_address,
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        for sock in (self._rep, self._pub):
            if sock is not None:
                sock.close(0)
        self._rep = None
        self._pub = None

    def publish(self, event: AvatarEventMessage) -> None:
        if self._pub is None:
            return
        envelope = {
            "topic": self.settings.topic,
            **event.to_dict(),
        }
        self._pub.send_string(json.dumps(envelope))

    def _loop(self) -> None:
        assert self._rep is not None
        while not self._stop.is_set():
            try:
                raw = self._rep.recv_string()
            except zmq.Again:
                continue
            except Exception:
                logger.exception("Errore recv ZMQ")
                break
            try:
                msg = AvatarMessage.from_dict(json.loads(raw))
                result = self.handler(msg)
                self._rep.send_string(json.dumps({"ok": True, **result}))
            except Exception as exc:
                logger.exception("Handler comando fallito")
                try:
                    self._rep.send_string(
                        json.dumps({"ok": False, "error": str(exc)})
                    )
                except Exception:
                    break
