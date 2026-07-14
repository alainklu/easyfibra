"""Optional ZeroMQ bridge for a Unity runtime.

The web API remains the source of truth. Unity can subscribe to the normalized
control stream without knowing Python internals or biometric details.
"""

from __future__ import annotations

import json


class ZeroMQPublisher:
    def __init__(self, endpoint: str = "tcp://127.0.0.1:5557") -> None:
        try:
            import zmq
        except ImportError as error:
            raise RuntimeError("Installa pyzmq per usare il bridge Unity.") from error
        self._context = zmq.Context.instance()
        self._socket = self._context.socket(zmq.PUB)
        self._socket.bind(endpoint)

    def publish_control(self, session_id: str, control: dict) -> None:
        self._socket.send_string(
            f"avatar.control {json.dumps({'session_id': session_id, 'control': control})}"
        )

    def close(self) -> None:
        self._socket.close()
