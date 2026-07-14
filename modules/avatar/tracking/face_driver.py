"""Driver espressioni da camera → ExpressionState."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from modules.avatar.protocol import ExpressionState
from modules.avatar.tracking.eye_tracker import EyeTracker


@dataclass
class FaceDriver:
    camera_index: int = 0
    expression_smoothing: float = 0.35
    eye_enabled: bool = True
    gaze_smoothing: float = 0.45
    _expression: ExpressionState | None = None
    _eye: EyeTracker | None = None
    _cap: cv2.VideoCapture | None = None

    def __post_init__(self) -> None:
        if self.eye_enabled:
            self._eye = EyeTracker(smoothing=self.gaze_smoothing)

    def open_camera(self) -> bool:
        self._cap = cv2.VideoCapture(self.camera_index)
        return bool(self._cap is not None and self._cap.isOpened())

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def estimate_from_path(self, image_path: str | Path) -> ExpressionState:
        img = cv2.imread(str(image_path))
        if img is None:
            return self._expression or ExpressionState()
        return self.estimate_from_bgr(img)

    def estimate_from_bgr(self, frame_bgr: np.ndarray) -> ExpressionState:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        mouth = gray[int(h * 0.62) : int(h * 0.85), int(w * 0.30) : int(w * 0.70)]
        brow = gray[int(h * 0.18) : int(h * 0.30), int(w * 0.25) : int(w * 0.75)]
        jaw_open = float(np.clip(np.std(mouth) / 50.0, 0.0, 1.0))
        smile = float(np.clip((np.mean(mouth[:, : mouth.shape[1] // 2]) -
                               np.mean(mouth[:, mouth.shape[1] // 2 :])) / 40.0 + 0.3, 0.0, 1.0))
        brow_raise = float(np.clip(np.std(brow) / 45.0, 0.0, 1.0))
        raw = ExpressionState(jaw_open=jaw_open, smile=smile, brow_raise=brow_raise)
        if self._expression is None:
            self._expression = raw
        else:
            self._expression = self._expression.smoothed_toward(raw, self.expression_smoothing)
        return self._expression

    def read_camera_frame(self) -> np.ndarray | None:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        return frame if ok else None

    @property
    def eye_tracker(self) -> EyeTracker | None:
        return self._eye
