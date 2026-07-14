"""Bus messaggi ZeroMQ per comunicazione Python-Unity e inter-modulo."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import zmq

from orchestrator.protocol import Message, MessageType

logger = logging.getLogger(__name__)

MessageHandler = Callable[[Message], None]


class MessageBus:
    """PUB/SUB event bus per streaming eventi tra moduli."""

    def __init__(self, endpoint: str, bind: bool = True):
        self.endpoint = endpoint
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.PUB if bind else zmq.SUB)
        self._handlers: dict[MessageType, list[MessageHandler]] = defaultdict(list)
        self._running = False
        self._thread: threading.Thread | None = None

        if bind:
            self._socket.bind(endpoint)
            logger.info("MessageBus PUB bound on %s", endpoint)
        else:
            self._socket.connect(endpoint)
            self._socket.setsockopt_string(zmq.SUBSCRIBE, "")
            logger.info("MessageBus SUB connected to %s", endpoint)

    def publish(self, message: Message) -> None:
        topic = message.type.value
        self._socket.send_multipart([topic.encode("utf-8"), message.to_bytes()])

    def subscribe(self, msg_type: MessageType, handler: MessageHandler) -> None:
        self._handlers[msg_type].append(handler)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        self._socket.close()
        self._context.term()

    def _receive_loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        while self._running:
            events = dict(poller.poll(100))
            if self._socket not in events:
                continue
            try:
                parts = self._socket.recv_multipart(flags=zmq.NOBLOCK)
                if len(parts) < 2:
                    continue
                message = Message.from_bytes(parts[1])
                for handler in self._handlers.get(message.type, []):
                    try:
                        handler(message)
                    except Exception:
                        logger.exception("Handler error for %s", message.type)
            except zmq.Again:
                continue
            except Exception:
                logger.exception("Receive loop error")


class ControlServer:
    """REQ/REP server per comandi sincroni all'orchestratore."""

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REP)
        self._socket.bind(endpoint)
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self._running = False
        self._thread: threading.Thread | None = None
        logger.info("ControlServer bound on %s", endpoint)

    def register(self, command: str, handler: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self._handlers[command] = handler

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        self._socket.close()
        self._context.term()

    def _serve_loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        while self._running:
            events = dict(poller.poll(500))
            if self._socket not in events:
                continue
            try:
                raw = self._socket.recv_json()
                command = raw.get("command", "")
                params = raw.get("params", {})
                handler = self._handlers.get(command)
                if handler:
                    result = handler(params)
                    self._socket.send_json({"ok": True, **result})
                else:
                    self._socket.send_json({"ok": False, "error": f"Unknown command: {command}"})
            except Exception as exc:
                logger.exception("Control server error")
                try:
                    self._socket.send_json({"ok": False, "error": str(exc)})
                except zmq.ZMQError:
                    pass


class ControlClient:
    """Client REQ per inviare comandi all'orchestratore."""

    def __init__(self, endpoint: str, timeout_ms: int = 5000):
        self.endpoint = endpoint
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REQ)
        self._socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self._socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self._socket.connect(endpoint)

    def send_command(self, command: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._socket.send_json({"command": command, "params": params or {}})
        return self._socket.recv_json()

    def close(self) -> None:
        self._socket.close()
        self._context.term()


def heartbeat_publisher(bus: MessageBus, source: str, interval: float = 5.0) -> threading.Thread:
    """Pubblica heartbeat periodici per monitoraggio moduli."""

    def _loop() -> None:
        while True:
            bus.publish(
                Message.create(
                    MessageType.SYSTEM_HEARTBEAT,
                    {"source": source, "uptime": time.time()},
                    source=source,
                )
            )
            time.sleep(interval)

    thread = threading.Thread(target=_loop, daemon=True)
    thread.start()
    return thread
