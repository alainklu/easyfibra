"""Renderer di fallback "billboard 2.5D": nessuna GPU richiesta.

Anima la foto ritagliata del cliente con trasformazioni 2D leggere:
- head pose -> traslazione/rotazione/prospettiva simulata della foto
- jawOpen   -> stiramento verticale della zona bocca
- blink     -> chiusura palpebre (scurimento zona occhi)

Serve per sviluppo senza GPU, demo e come degradazione controllata se
GAGAvatar/CUDA non sono disponibili sul totem. La qualita e volutamente
inferiore al renderer Gaussian.
"""

from __future__ import annotations

import numpy as np

from avatar_module.generation.generator import GeneratedAvatar
from avatar_module.rendering.base import Renderer
from avatar_module.state import AvatarState


class BillboardRenderer(Renderer):
    def __init__(self, config):
        self._config = config
        self._source: np.ndarray | None = None
        self._size = 512

    def load(self, avatar: GeneratedAvatar) -> None:
        import cv2

        image = cv2.imread(str(avatar.source_image))
        if image is None:
            raise ValueError(f"Immagine avatar non leggibile: {avatar.source_image}")
        self._size = self._config.generation.image_size
        self._source = cv2.resize(image, (self._size, self._size))

    def render(self, state: AvatarState) -> np.ndarray:
        import cv2

        assert self._source is not None, "load() non chiamato"
        size = self._size
        frame = self._source.copy()

        # 1. Bocca: stira verticalmente il terzo inferiore in base a jawOpen.
        jaw = state.blendshapes.get("jawOpen", 0.0)
        if jaw > 0.01:
            mouth_top = int(size * 0.62)
            region = frame[mouth_top:, :]
            stretched_h = int(region.shape[0] * (1.0 + jaw * 0.22))
            stretched = cv2.resize(region, (size, stretched_h))
            frame[mouth_top:, :] = stretched[: size - mouth_top, :]

        # 2. Blink: abbassa le "palpebre" sfumando la banda degli occhi.
        blink = max(
            state.blendshapes.get("eyeBlinkLeft", 0.0),
            state.blendshapes.get("eyeBlinkRight", 0.0),
        )
        if blink > 0.05:
            eye_top = int(size * 0.32)
            eye_bottom = int(size * 0.45)
            band = frame[eye_top:eye_bottom, :].astype(np.float32)
            skin = frame[eye_top - 8 : eye_top - 2, :].astype(np.float32).mean(
                axis=0, keepdims=True
            )
            frame[eye_top:eye_bottom, :] = (
                band * (1.0 - blink) + skin * blink
            ).astype(np.uint8)

        # 3. Head pose: rotazione (roll) + shear prospettico per yaw/pitch.
        yaw_shift = state.head_pose.yaw / 45.0 * size * 0.08
        pitch_shift = -state.head_pose.pitch / 45.0 * size * 0.06
        matrix = cv2.getRotationMatrix2D(
            (size / 2, size / 2), -state.head_pose.roll, 1.0
        )
        matrix[0, 2] += yaw_shift
        matrix[1, 2] += pitch_shift
        frame = cv2.warpAffine(
            frame, matrix, (size, size),
            borderMode=cv2.BORDER_REPLICATE,
        )
        return frame
