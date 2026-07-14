#!/usr/bin/env python3
"""Esempio di integrazione del modulo avatar con l'orchestratore Python del
sistema umanoide.

Mostra come un orchestratore tipico:
1. istanzia ``AvatarPipeline`` con la configurazione del sistema;
2. arruola l'avatar del cliente da una foto (es. presa al primo contatto);
3. avvia il loop di animazione realtime;
4. inietta chunk audio dal proprio modulo TTS per il lipsync;
5. inietta eventi dal proprio modulo di riconoscimento biometrico;
6. pilota le espressioni in risposta alla logica di dialogo.

Questo script usa backend "mock"/in-process per essere eseguibile senza
telecamera, GPU o servizi esterni: sostituire con le implementazioni reali
(GAGAvatar, ZMQ verso il modulo biometrico/TTS reale, ecc.) in produzione.
"""

from __future__ import annotations

import time

import numpy as np

from avatar_engine.config import AvatarEngineConfig, GenerationConfig, RenderingConfig
from avatar_engine.integrations.biometric_client import BiometricIdentity
from avatar_engine.integrations.tts_client import InProcessTtsAudioSource, TtsAudioChunk
from avatar_engine.pipeline import AvatarPipeline


class MockOrchestrator:
    """Sostituto minimale dell'orchestratore reale del sistema, per la demo."""

    def __init__(self) -> None:
        config = AvatarEngineConfig(
            generation=GenerationConfig(backend="mock"),
            rendering=RenderingConfig(backend="null"),
        )
        self.tts_source = InProcessTtsAudioSource()
        self.avatar = AvatarPipeline(
            config,
            tts_source=self.tts_source,
            on_person_recognized=self._on_person_recognized,
        )
        self._known_avatars: dict[str, object] = {}

    def _on_person_recognized(self, identity: BiometricIdentity):
        # Nel sistema reale: lookup del profilo cliente -> asset avatar gia'
        # generato in una precedente visita, oppure None se e' un nuovo cliente
        # (in tal caso l'orchestratore tipicamente richiama enroll_from_camera).
        return self._known_avatars.get(identity.person_id)

    def on_new_customer_photo(self, image_bgr: np.ndarray) -> str:
        asset = self.avatar.enroll_from_image(image_bgr)
        self._known_avatars[asset.avatar_id] = asset
        return asset.avatar_id

    def say(self, text: str) -> None:
        # Nel sistema reale: il TTS sintetizza `text` e pubblica chunk audio via
        # ZMQ (ZmqTtsAudioSource) o li inietta qui direttamente (in-process).
        print(f"[TTS] avatar dice: {text!r}")
        self.avatar.set_expression("happy", 0.6)
        sample_rate = 16000
        duration_s = min(len(text) * 0.06, 3.0)
        t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
        fake_speech = (0.4 * np.sin(2 * np.pi * 180 * t) * np.sin(2 * np.pi * 3 * t) ** 2).astype(np.float32)

        chunk_size = int(sample_rate * 0.02)
        for start in range(0, len(fake_speech), chunk_size):
            chunk_samples = fake_speech[start : start + chunk_size]
            self.tts_source.push(TtsAudioChunk(samples=chunk_samples, sample_rate=sample_rate, timestamp=time.time()))
            time.sleep(0.02)

    def on_biometric_identity(self, identity: BiometricIdentity) -> None:
        self.avatar.handle_biometric_identity(identity)

    def run_demo(self) -> None:
        self.avatar.start()
        try:
            photo = (np.random.rand(300, 300, 3) * 255).astype(np.uint8)
            avatar_id = self.on_new_customer_photo(photo)
            print(f"avatar generato per il cliente: {avatar_id}")

            self.on_biometric_identity(
                BiometricIdentity(
                    timestamp=time.time(), person_id=avatar_id, confidence=0.98, is_known=True, track_position=(0.2, 0.0)
                )
            )

            self.say("Ciao! Benvenuto, come posso aiutarti oggi?")
            time.sleep(0.5)
        finally:
            self.avatar.close()


if __name__ == "__main__":
    MockOrchestrator().run_demo()
