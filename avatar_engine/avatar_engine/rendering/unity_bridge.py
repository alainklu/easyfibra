"""Bridge Python -> Unity via ZeroMQ.

Il rendering vero e proprio del Gaussian Splat avviene lato Unity (o qualunque
motore/renderer esterno) tramite un plugin che:

1. si sottoscrive al topic ``avatar/control`` per i comandi (``load_avatar``,
   ``set_expression``, ...) e carica/aggiorna il modello 3D Gaussian Splatting
   (es. tramite un pacchetto Unity per 3DGS come UnityGaussianSplatting);
2. si sottoscrive al topic ``avatar/state`` per il flusso ad alta frequenza di
   pose/sguardo/blendshape/apertura bocca e li applica al modello caricato;
3. pubblica (PUSH) eventi/telemetria (avatar caricato, FPS, errori) sul canale
   eventi, raccolti qui da :class:`avatar_engine.transport.zmq_bus.EventsCollector`.

Questo modulo Python implementa solo il lato "server" del bridge (la
pubblicazione stato/comandi + raccolta eventi): il plugin Unity/C# e' fuori
scope per questo package Python ed e' documentato in docs/ARCHITECTURE.md.
"""

from __future__ import annotations

from avatar_engine.config import ZmqConfig
from avatar_engine.generation.base import AvatarAsset
from avatar_engine.rendering.base import RendererBackend
from avatar_engine.transport.protocol import AvatarStateMessage, ControlCommand, EventMessage
from avatar_engine.transport.zmq_bus import ControlPublisher, EventsCollector, StatePublisher


class UnityZmqRenderer(RendererBackend):
    name = "unity_zmq"

    def __init__(self, config: ZmqConfig | None = None) -> None:
        self.config = config or ZmqConfig()
        self._state_pub = StatePublisher(self.config.state_pub_endpoint)
        self._control_pub = ControlPublisher(self.config.control_pub_endpoint)
        self._events = EventsCollector(self.config.events_pull_endpoint)

    def load_avatar(self, asset: AvatarAsset) -> None:
        command = ControlCommand(command="load_avatar", params=asset.to_dict())
        self._control_pub.send(command, self.config.topic_control)

    def send_command(self, command: ControlCommand) -> None:
        self._control_pub.send(command, self.config.topic_control)

    def push_state(self, state_message: AvatarStateMessage) -> None:
        self._state_pub.send(state_message, self.config.topic_state)

    def poll_events(self) -> EventMessage | None:
        return self._events.recv()

    def close(self) -> None:
        self._state_pub.close()
        self._control_pub.close()
        self._events.close()

    @property
    def resolved_endpoints(self) -> dict[str, str]:
        """Endpoint effettivi (utile con porte 'wildcard' ``tcp://host:*`` nei test)."""

        return {
            "state": self._state_pub.resolved_endpoint,
            "control": self._control_pub.resolved_endpoint,
            "events": self._events.endpoint,
        }
