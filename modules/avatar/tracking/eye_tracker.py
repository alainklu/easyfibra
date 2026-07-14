"""Stima sguardo da landmark / FLAME eyeball pose.

In produzione GAGAvatar_track espone eyeball pose; qui forniamo un estimator
OpenCV leggero + API compatibile con smoothing dell'orchestratore.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from modules.avatar.protocol import GazeState


@dataclass
class EyeTracker:
    smoothing: float = 0.45
    _state: GazeState | None = None

    def reset(self) -> None:
        self._state = None

    def estimate_from_bgr(self, frame_bgr: np.ndarray) -> GazeState:
        """Stima grezza: asymmetry luminanza occhi sinistro/destro + centroidi."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        # ROI approssimative occhi (metà superiore del volto)
        left = gray[int(h * 0.28) : int(h * 0.45), int(w * 0.22) : int(w * 0.42)]
        right = gray[int(h * 0.28) : int(h * 0.45), int(w * 0.58) : int(w * 0.78)]
        yaw = self._centroid_offset(left) - self._centroid_offset(right)
        pitch = (
            self._vertical_offset(left) + self._vertical_offset(right)
        ) * 0.5
        left_open = self._openness(left)
        right_open = self._openness(right)
        raw = GazeState(
            yaw=float(np.clip(yaw, -0.6, 0.6)),
            pitch=float(np.clip(pitch, -0.4, 0.4)),
            left_open=left_open,
            right_open=right_open,
        )
        if self._state is None:
            self._state = raw
        else:
            self._state = self._state.smoothed_toward(raw, self.smoothing)
        return self._state

    def from_flame_eyeball(self, left_xyz: list[float], right_xyz: list[float]) -> GazeState:
        """Converte eyeball pose FLAME (GAGAvatar_track) in GazeState."""
        # Media delle componenti x/y come yaw/pitch normalizzati
        yaw = float((left_xyz[0] + right_xyz[0]) * 0.5) if left_xyz and right_xyz else 0.0
        pitch = float((left_xyz[1] + right_xyz[1]) * 0.5) if left_xyz and right_xyz else 0.0
        raw = GazeState(yaw=yaw, pitch=pitch, left_open=1.0, right_open=1.0)
        if self._state is None:
            self._state = raw
        else:
            self._state = self._state.smoothed_toward(raw, self.smoothing)
        return self._state

    @staticmethod
    def _centroid_offset(roi: np.ndarray) -> float:
        if roi.size == 0:
            return 0.0
        inv = 255 - roi
        ys, xs = np.mgrid[0 : roi.shape[0], 0 : roi.shape[1]]
        wsum = float(inv.sum()) + 1e-6
        cx = float((xs * inv).sum() / wsum)
        return (cx / max(roi.shape[1] - 1, 1)) * 2 - 1

    @staticmethod
    def _vertical_offset(roi: np.ndarray) -> float:
        if roi.size == 0:
            return 0.0
        inv = 255 - roi
        ys, xs = np.mgrid[0 : roi.shape[0], 0 : roi.shape[1]]
        wsum = float(inv.sum()) + 1e-6
        cy = float((ys * inv).sum() / wsum)
        return (cy / max(roi.shape[0] - 1, 1)) * 2 - 1

    @staticmethod
    def _openness(roi: np.ndarray) -> float:
        if roi.size == 0:
            return 1.0
        # Più contrasto verticale ≈ occhio più aperto
        v = float(np.std(roi)) / 64.0
        return float(np.clip(v, 0.05, 1.0))
