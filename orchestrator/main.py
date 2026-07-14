"""Orchestratore principale del sistema umanoide interattivo."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time

from orchestrator.config import SystemConfig, load_config
from orchestrator.message_bus import ControlServer, MessageBus, heartbeat_publisher
from orchestrator.protocol import Message, MessageType

logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Orchestratore Python centrale.

    Coordina i moduli avatar, TTS e biometrics via ZeroMQ:
    - Event bus PUB/SUB per streaming (audio, face, frame metadata)
    - Control server REQ/REP per comandi sincroni
    """

    def __init__(self, config: SystemConfig | None = None):
        self.config = config or load_config()
        self._bus = MessageBus(self.config.orchestrator.event_bus_endpoint, bind=True)
        self._control = ControlServer(self.config.orchestrator.control_endpoint)
        self._running = False
        self._modules: dict[str, threading.Thread] = {}
        self._avatar_service = None
        self._tts_module = None
        self._bio_module = None

    def start(self) -> None:
        self._register_control_handlers()
        self._register_event_handlers()
        self._bus.start()
        self._control.start()
        heartbeat_publisher(self._bus, source="orchestrator")
        self._running = True
        logger.info("Orchestratore avviato")

    def stop(self) -> None:
        self._running = False
        if self._avatar_service:
            self._avatar_service.stop()
        if self._tts_module:
            self._tts_module.stop()
        if self._bio_module:
            self._bio_module.stop()
        self._control.stop()
        self._bus.stop()

    def _register_control_handlers(self) -> None:
        self._control.register("status", self._cmd_status)
        self._control.register("speak", self._cmd_speak)
        self._control.register("create_avatar", self._cmd_create_avatar)
        self._control.register("enroll_face", self._cmd_enroll_face)
        self._control.register("start_modules", self._cmd_start_modules)
        self._control.register("stop_modules", self._cmd_stop_modules)

    def _register_event_handlers(self) -> None:
        self._bus.subscribe(MessageType.AVATAR_STATUS, self._on_avatar_status)
        self._bus.subscribe(MessageType.BIOMETRIC_IDENTIFIED, self._on_client_identified)
        self._bus.subscribe(MessageType.SYSTEM_HEARTBEAT, self._on_heartbeat)

    def _cmd_status(self, params: dict) -> dict:
        return {
            "orchestrator": "running",
            "modules": {
                "avatar": self.config.modules.avatar.enabled,
                "tts": self.config.modules.tts.enabled,
                "biometrics": self.config.modules.biometrics.enabled,
            },
            "display": self.config.display.model_dump(),
        }

    def _cmd_speak(self, params: dict) -> dict:
        text = params.get("text", "")
        if not text:
            return {"error": "Parametro 'text' richiesto"}
        self._ensure_tts()
        audio_path = self._tts_module.speak(text)
        return {"audio_path": audio_path}

    def _cmd_create_avatar(self, params: dict) -> dict:
        image_path = params.get("image_path")
        client_id = params.get("client_id")
        if not image_path:
            return {"error": "Parametro 'image_path' richiesto"}
        self._bus.publish(
            Message.create(
                MessageType.AVATAR_CREATE,
                {"image_path": image_path, "client_id": client_id},
                source="orchestrator",
            )
        )
        return {"status": "avatar_create_requested"}

    def _cmd_enroll_face(self, params: dict) -> dict:
        client_id = params.get("client_id")
        image_path = params.get("image_path")
        if not client_id or not image_path:
            return {"error": "Parametri 'client_id' e 'image_path' richiesti"}
        self._ensure_biometrics()
        self._bio_module.enroll(client_id, image_path)
        return {"status": "enrolled", "client_id": client_id}

    def _cmd_start_modules(self, params: dict) -> dict:
        started = []
        if params.get("avatar", True) and self.config.modules.avatar.enabled:
            self._start_avatar()
            started.append("avatar")
        if params.get("tts", True) and self.config.modules.tts.enabled:
            self._ensure_tts()
            started.append("tts")
        if params.get("biometrics", True) and self.config.modules.biometrics.enabled:
            self._start_biometrics()
            started.append("biometrics")
        return {"started": started}

    def _cmd_stop_modules(self, params: dict) -> dict:
        self.stop()
        return {"status": "stopped"}

    def _start_avatar(self) -> None:
        if self._avatar_service:
            return
        from modules.avatar.service import AvatarService

        self._avatar_service = AvatarService(self.config)
        self._avatar_service.start()
        thread = threading.Thread(target=self._avatar_service.run_loop, daemon=True)
        thread.start()
        self._modules["avatar"] = thread
        logger.info("Modulo avatar avviato")

    def _ensure_tts(self) -> None:
        if self._tts_module:
            return
        from modules.tts import TtsModule

        self._tts_module = TtsModule(self.config)
        self._tts_module.start()

    def _start_biometrics(self) -> None:
        if self._bio_module:
            return
        from modules.biometrics import BiometricsModule

        self._bio_module = BiometricsModule(self.config)
        self._bio_module.start()
        thread = threading.Thread(target=self._bio_module.run_loop, daemon=True)
        thread.start()
        self._modules["biometrics"] = thread

    def _ensure_biometrics(self) -> None:
        if not self._bio_module:
            self._start_biometrics()

    def _on_avatar_status(self, message: Message) -> None:
        logger.info("Avatar status: %s - %s", message.payload.get("status"), message.payload.get("detail"))

    def _on_client_identified(self, message: Message) -> None:
        client_id = message.payload.get("client_id")
        logger.info("Cliente identificato: %s (confidence=%.2f)", client_id, message.payload.get("confidence", 0))

    def _on_heartbeat(self, message: Message) -> None:
        logger.debug("Heartbeat da %s", message.payload.get("source"))

    def run(self) -> None:
        self.start()

        # Avvia moduli configurati
        self._cmd_start_modules({})

        logger.info("Sistema pronto. Ctrl+C per terminare.")
        try:
            while self._running:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestratore Umanoide Interattivo")
    parser.add_argument("--config", default=None, help="Path config YAML")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    config = load_config(args.config)
    orchestrator = Orchestrator(config)

    def _shutdown(signum, frame):
        orchestrator.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    orchestrator.run()


if __name__ == "__main__":
    main()
