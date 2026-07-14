"""Bridge tra il riconoscimento biometrico del sistema e il modulo avatar.

Casi d'uso coperti:
1. Cliente riconosciuto -> carica il suo avatar salvato e saluta.
2. Cliente nuovo        -> genera l'avatar dalla foto della telecamera
                           (o da una foto fornita dal sistema biometrico).
3. Persona rilevata/persa (eventi dal tracker del modulo avatar) ->
   callback verso il sistema biometrico per avviare l'identificazione.

Il modulo biometrico puo essere qualsiasi sistema che esponga gli hook
`on_person_detected` / identificazione: questo bridge non impone framework.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from avatar_module.integration.client import AvatarClient, AvatarError

logger = logging.getLogger(__name__)


class BiometricBridge:
    def __init__(self, client: AvatarClient, avatars_dir: str | Path = "data/avatars"):
        self._client = client
        self._avatars_dir = Path(avatars_dir)

    # -- Dal biometrico verso l'avatar ------------------------------------------

    def on_person_identified(self, person_id: str, photo_path: str | None = None) -> dict:
        """Da chiamare quando il sistema biometrico identifica una persona.

        Carica l'avatar esistente della persona; se non esiste lo genera
        dalla foto fornita, o in ultima istanza dalla telecamera.
        """
        avatar_id = f"person_{person_id}"
        if (self._avatars_dir / avatar_id / "meta.json").exists():
            logger.info("Avatar esistente per %s: carico", person_id)
            return self._client.load_avatar(avatar_id)
        if photo_path:
            logger.info("Genero avatar per %s da %s", person_id, photo_path)
            return self._client.generate_from_image(photo_path, avatar_id=avatar_id)
        logger.info("Genero avatar per %s dalla telecamera", person_id)
        return self._client.generate_from_camera(avatar_id=avatar_id)

    def on_person_unknown(self) -> None:
        """Persona non riconosciuta: espressione di benvenuto neutra."""
        self._client.set_expression("listening")

    # -- Dall'avatar verso il biometrico -------------------------------------------

    def watch_presence(
        self,
        on_detected: Callable[[], None],
        on_lost: Callable[[], None] | None = None,
    ):
        """Inoltra al sistema biometrico gli eventi di presenza della persona.

        Tipicamente `on_detected` avvia la cattura/identificazione biometrica.
        Ritorna il thread di ascolto (daemon).
        """

        def dispatch(name: str, _data: dict) -> None:
            try:
                if name == "person_detected":
                    on_detected()
                elif name == "person_lost" and on_lost is not None:
                    on_lost()
            except Exception:
                logger.exception("Errore nella callback biometrica %s", name)

        return self._client.on_event(["person_detected", "person_lost"], dispatch)

    def has_avatar(self, person_id: str) -> bool:
        return (self._avatars_dir / f"person_{person_id}" / "meta.json").exists()

    def greet(self, person_name: str | None = None) -> None:
        """Espressione di saluto; il testo va poi sintetizzato via TTSBridge."""
        try:
            self._client.set_expression("happy")
        except AvatarError:
            logger.exception("Impossibile impostare l'espressione di saluto")
