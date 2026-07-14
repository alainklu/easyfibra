"""Renderer Python puro (senza Unity) per l'avatar.

Espone due modalita', selezionabili tramite ``mode``:

- ``"placeholder"`` (default, zero dipendenze GPU): disegna con OpenCV una
  rappresentazione 2D stilizzata del volto, pilotata dallo stesso
  ``AvatarStateMessage`` usato dal resto della pipeline (pose, sguardo,
  blendshape, apertura bocca). Utile per test/CI, debug senza GPU, e come
  fallback quando non e' disponibile un renderer 3DGS accelerato.
- ``"gsplat"`` (opzionale, richiede GPU + libreria ``gsplat`` installata e un
  vero asset ``.ply`` prodotto da GAGAvatar/SplattingAvatar): rasterizza i
  Gaussian Splat 3D reali in tempo reale. L'integrazione con ``gsplat`` e'
  isolata in :meth:`_render_gsplat_frame` cosi' da poter essere completata
  quando si dispone di GPU e asset reali, senza toccare il resto del modulo.

Il rendering "vero" a 3D Gaussian Splatting con priors 3DMM (GAGAvatar) o mesh
embedding (SplattingAvatar) richiede tipicamente CUDA per la rasterizzazione
differenziabile: su un Ubuntu x86 senza GPU dedicata questo backend "placeholder"
permette comunque di validare l'intera pipeline end-to-end (capture -> generazione
-> animazione -> lipsync -> transport -> rendering) prima di introdurre la GPU.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from avatar_engine.config import DisplayConfig
from avatar_engine.generation.base import AvatarAsset
from avatar_engine.rendering.base import RendererBackend
from avatar_engine.transport.protocol import AvatarStateMessage, EventMessage

RenderMode = Literal["placeholder", "gsplat"]


class PythonGaussianSplatRenderer(RendererBackend):
    name = "python_gsplat"

    def __init__(self, display: DisplayConfig | None = None, *, mode: RenderMode = "placeholder") -> None:
        self.display = display or DisplayConfig()
        self.mode = mode
        self._asset: AvatarAsset | None = None
        self._last_state: AvatarStateMessage | None = None
        # Risoluzione di lavoro del canvas placeholder: manteniamo un frame
        # "logico" piu' piccolo del pannello 40" fisico per restare leggeri in
        # CPU; l'upscaling verso la risoluzione display avviene solo al momento
        # dell'output finale (``render_frame``).
        self._canvas_size = 512

        if mode == "gsplat":
            self._init_gsplat_backend()

    def _init_gsplat_backend(self) -> None:
        try:
            import gsplat  # noqa: F401
        except ImportError as exc:  # pragma: no cover - richiede dipendenza opzionale + GPU
            raise RuntimeError(
                "modalita' 'gsplat' richiede la libreria 'gsplat' (pip install gsplat) "
                "e una GPU CUDA. Usare mode='placeholder' se non disponibili."
            ) from exc

    def load_avatar(self, asset: AvatarAsset) -> None:
        self._asset = asset

    def push_state(self, state_message: AvatarStateMessage) -> None:
        self._last_state = state_message

    def poll_events(self) -> EventMessage | None:
        return None

    def render_frame(self) -> np.ndarray:
        """Renderizza e ritorna il frame corrente (BGR, HxWx3 uint8)."""

        if self.mode == "gsplat":
            return self._render_gsplat_frame()
        return self._render_placeholder_frame()

    def _render_gsplat_frame(self) -> np.ndarray:  # pragma: no cover - richiede GPU
        raise NotImplementedError(
            "rasterizzazione gsplat non ancora collegata: implementare qui il caricamento "
            "dell'asset .ply (self._asset.model_path) e la rasterizzazione guidata da "
            "self._last_state usando la libreria 'gsplat'."
        )

    def _render_placeholder_frame(self) -> np.ndarray:
        import cv2

        size = self._canvas_size
        frame = np.full((size, size, 3), (30, 24, 20), dtype=np.uint8)
        state = self._last_state

        cx, cy = size // 2, size // 2
        face_radius = int(size * 0.32)

        yaw = state.head_yaw_deg if state else 0.0
        pitch = state.head_pitch_deg if state else 0.0
        roll = state.head_roll_deg if state else 0.0
        gaze_x = state.gaze_x if state else 0.0
        gaze_y = state.gaze_y if state else 0.0
        mouth_open = state.mouth_open if state else 0.0
        blendshapes = state.blendshapes if state else {}

        offset_x = int((yaw / 90.0) * face_radius * 0.6)
        offset_y = int((pitch / 90.0) * face_radius * 0.6)
        face_center = (cx + offset_x, cy + offset_y)

        smile = blendshapes.get("happy", 0.0)
        skin_color = (140, 170, 200)
        cv2.circle(frame, face_center, face_radius, skin_color, thickness=-1, lineType=cv2.LINE_AA)

        eye_offset_x = int(face_radius * 0.38)
        eye_offset_y = int(-face_radius * 0.12)
        eye_radius = max(int(face_radius * 0.14), 4)
        for side in (-1, 1):
            eye_base = (face_center[0] + side * eye_offset_x, face_center[1] + eye_offset_y)
            cv2.circle(frame, eye_base, eye_radius, (245, 245, 245), thickness=-1, lineType=cv2.LINE_AA)
            pupil_offset = (int(gaze_x * eye_radius * 0.6), int(gaze_y * eye_radius * 0.6))
            pupil_center = (eye_base[0] + pupil_offset[0], eye_base[1] + pupil_offset[1])
            cv2.circle(frame, pupil_center, max(int(eye_radius * 0.5), 2), (20, 20, 20), thickness=-1, lineType=cv2.LINE_AA)

        mouth_center = (face_center[0], face_center[1] + int(face_radius * 0.45))
        mouth_width = int(face_radius * (0.55 + 0.15 * smile))
        mouth_height = max(int(face_radius * 0.08 + face_radius * 0.35 * mouth_open), 2)
        mouth_color = (60, 40, 90)
        cv2.ellipse(
            frame,
            mouth_center,
            (mouth_width, mouth_height),
            0,
            0,
            360,
            mouth_color,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

        if abs(roll) > 0.5:
            rot_matrix = cv2.getRotationMatrix2D((float(cx), float(cy)), roll, 1.0)
            frame = cv2.warpAffine(frame, rot_matrix, (size, size), borderValue=(30, 24, 20))

        target_size = min(self.display.width_px, self.display.height_px)
        if target_size and target_size != size:
            scale = max(target_size // size, 1)
            if scale > 1:
                frame = cv2.resize(frame, (size * scale, size * scale), interpolation=cv2.INTER_NEAREST)

        return frame

    def close(self) -> None:
        self._asset = None
        self._last_state = None
