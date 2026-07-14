"""Orchestratore hardware-agnostic per le due demo avatar.

I provider reali (camera, biometria, TTS, ESP32, touch) implementano le
interfacce sottostanti; le demo usano gli adapter simulati.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
import logging
from typing import AsyncIterator, Callable

from shared.protocol import AvatarCommand, AvatarState, Emotion

LOG = logging.getLogger(__name__)


class VisionProvider(ABC):
    @abstractmethod
    async def people(self) -> AsyncIterator[tuple[float, float, str | None]]:
        """Produce coordinate normalizzate (-1..1) e un ID pseudonimo opzionale."""


class TtsProvider(ABC):
    @abstractmethod
    async def speak(self, text: str) -> AsyncIterator[float]:
        """Produce intensità bocca 0..1 mentre pronuncia text."""


class AvatarOrchestrator:
    def __init__(self, publish: Callable[[AvatarCommand], None]) -> None:
        self.publish = publish
        self.state = AvatarState.IDLE

    def transition(self, state: AvatarState, *, emotion: Emotion | None = None) -> None:
        self.state = state
        payload = {"state": state.value}
        if emotion:
            payload["emotion"] = emotion.value
        self.publish(AvatarCommand.create("state", **payload))

    async def watch(self, vision: VisionProvider) -> None:
        self.transition(AvatarState.DETECTING)
        async for x, y, person_id in vision.people():
            self.transition(AvatarState.WATCHING)
            self.publish(AvatarCommand.create("gaze", x=x, y=y))
            if person_id:
                # Non inviare dati biometrici grezzi al renderer: solo un alias deciso
                # dal servizio biometrico autorizzato e con consenso dell'utente.
                self.publish(AvatarCommand.create("identity", alias=person_id))
                self.transition(AvatarState.INTERACTING, emotion=Emotion.HAPPY)

    async def say(self, text: str, tts: TtsProvider, emotion: Emotion = Emotion.NEUTRAL) -> None:
        self.transition(AvatarState.SPEAKING, emotion=emotion)
        self.publish(AvatarCommand.create("speech", text=text))
        async for openness in tts.speak(text):
            self.publish(AvatarCommand.create("viseme", openness=max(0.0, min(1.0, openness))))
        self.transition(AvatarState.IDLE)


class DemoTts(TtsProvider):
    """Sostituire con Piper/Coqui/Azure; simula campioni di viseme."""
    async def speak(self, text: str) -> AsyncIterator[float]:
        for index, _ in enumerate(text):
            yield (index % 5) / 4
            await asyncio.sleep(0.045)


async def demo_events() -> AsyncIterator[tuple[float, float, str | None]]:
    while True:
        yield 0.25, -0.1, "Cliente demo"
        await asyncio.sleep(4)


class DemoVision(VisionProvider):
    def people(self) -> AsyncIterator[tuple[float, float, str | None]]:
        return demo_events()
