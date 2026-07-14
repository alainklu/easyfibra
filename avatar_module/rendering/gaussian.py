"""Renderer 3D Gaussian Splatting basato su GAGAvatar (NeurIPS 2024).

Pipeline per-frame:
1. `AvatarState` (blendshape ARKit + head pose) -> parametri FLAME
2. forward del ramo di reenactment di GAGAvatar con le feature one-shot
   estratte in fase di generazione (nessuna ri-estrazione per frame)
3. rasterizzazione Gaussian Splatting -> frame BGR

GAGAvatar renderizza a ~60-90 fps su GPU consumer (RTX 3060+), piu che
sufficiente per il target di 30 fps del monitor.

La conversione ARKit->FLAME usa una mappa lineare sui primi coefficienti di
espressione FLAME: e una approssimazione pratica e ampiamente usata (gli
stessi rig ARKit sono definiti come combinazioni lineari di basi facciali).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from avatar_module.generation.generator import GeneratedAvatar
from avatar_module.rendering.base import Renderer
from avatar_module.state import AvatarState

logger = logging.getLogger(__name__)

# Mappa (blendshape ARKit) -> (indice coeff. espressione FLAME, scala).
# I primi coefficienti FLAME catturano apertura bocca, sorriso, sopracciglia:
# la mappa e stata scelta per corrispondenza qualitativa delle basi.
_ARKIT_TO_FLAME: dict[str, list[tuple[int, float]]] = {
    "jawOpen": [(0, 1.6)],
    "mouthSmileLeft": [(1, 0.9)],
    "mouthSmileRight": [(1, 0.9)],
    "mouthFrownLeft": [(1, -0.8)],
    "mouthFrownRight": [(1, -0.8)],
    "mouthFunnel": [(2, 1.2)],
    "mouthPucker": [(2, 0.9)],
    "mouthStretchLeft": [(3, 0.8)],
    "mouthStretchRight": [(3, 0.8)],
    "browInnerUp": [(4, 1.0)],
    "browDownLeft": [(4, -0.7)],
    "browDownRight": [(4, -0.7)],
    "browOuterUpLeft": [(5, 0.6)],
    "browOuterUpRight": [(5, 0.6)],
    "eyeSquintLeft": [(6, 0.5)],
    "eyeSquintRight": [(6, 0.5)],
    "cheekPuff": [(7, 1.0)],
    "noseSneerLeft": [(8, 0.5)],
    "noseSneerRight": [(8, 0.5)],
}
_FLAME_EXPRESSION_DIM = 100  # dimensione standard dello spazio espressioni FLAME


def load_gagavatar_model(repo: Path, checkpoint: Path, device: str):
    """Carica modello e engine di tracking di GAGAvatar dal repo clonato.

    Ritorna (model, engines) dove engines contiene almeno `track_image`.
    Isolato in una funzione per essere riusato dalla generazione one-shot.
    """
    import sys

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    import torch

    # Import interni del repo GAGAvatar (https://github.com/xg-chu/GAGAvatar).
    from models import GAGAvatar  # type: ignore
    from engines import CoreEngine  # type: ignore

    engine = CoreEngine(device=device)
    model = GAGAvatar()
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state, strict=False)
    model = model.to(device).eval()
    engines = {"track_image": engine.track_image, "core": engine}
    return model, engines


class GaussianRenderer(Renderer):
    def __init__(self, config):
        self._config = config
        self._model = None
        self._engines = None
        self._features = None
        self._source_data = None
        self._device = "cuda"

    def load(self, avatar: GeneratedAvatar) -> None:
        import torch

        gen = self._config.generation
        self._device = gen.device if torch.cuda.is_available() else "cpu"
        repo = Path(gen.gagavatar_repo)
        self._model, self._engines = load_gagavatar_model(
            repo, Path(gen.checkpoint_path), self._device
        )
        bundle = torch.load(
            str(avatar.features_file), map_location=self._device, weights_only=False
        )
        self._features = bundle["features"]
        self._source_data = bundle["source_data"]
        logger.info("GaussianRenderer pronto (device=%s)", self._device)

    def render(self, state: AvatarState) -> np.ndarray:
        import torch

        expression, jaw_pose, eye_pose, head_rotation = self._state_to_flame(state)
        driver = {
            "expression": expression,
            "jaw_pose": jaw_pose,
            "eye_pose": eye_pose,
            "rotation": head_rotation,
        }
        with torch.no_grad():
            image = self._model.forward_reenactment(
                self._features, self._source_data, driver
            )
        # (3,H,W) float [0,1] RGB -> (H,W,3) uint8 BGR
        frame = (image.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        return frame[:, :, ::-1].copy()

    # -- Conversione stato -> parametri FLAME ---------------------------------

    def _state_to_flame(self, state: AvatarState):
        import torch

        coefficients = np.zeros(_FLAME_EXPRESSION_DIM, dtype=np.float32)
        for name, weight in state.blendshapes.items():
            for index, scale in _ARKIT_TO_FLAME.get(name, ()):
                coefficients[index] += weight * scale
        expression = torch.from_numpy(coefficients).unsqueeze(0).to(self._device)

        # Mascella: rotazione attorno all'asse X in radianti (max ~0.35 rad).
        jaw = state.blendshapes.get("jawOpen", 0.0) * 0.35
        jaw_pose = torch.tensor([[jaw, 0.0, 0.0]], device=self._device)

        # Occhi: dallo sguardo normalizzato a radianti (max ~15 gradi).
        eye_yaw = -state.gaze.x * math.radians(15)
        eye_pitch = -state.gaze.y * math.radians(10)
        eye_pose = torch.tensor(
            [[eye_pitch, eye_yaw, 0.0, eye_pitch, eye_yaw, 0.0]], device=self._device
        )

        head = torch.tensor(
            [[
                math.radians(state.head_pose.pitch),
                math.radians(state.head_pose.yaw),
                math.radians(state.head_pose.roll),
            ]],
            device=self._device,
        )
        return expression, jaw_pose, eye_pose, head

    def close(self) -> None:
        self._model = None
        self._features = None
