"""Backend mock: avatar procedurale senza GPU/pesi.

Utile per CI, sviluppo orchestratore e validazione IPC su Ubuntu
anche senza checkpoint GAGAvatar.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.avatar.config import AvatarConfig
from modules.avatar.protocol import ExpressionState, GazeState

from .base import AvatarBackend, RenderFrame


class MockAvatarBackend(AvatarBackend):
    name = "mock"

    def __init__(self, config: AvatarConfig) -> None:
        self.config = config
        self.identity_id: str | None = None
        self.photo_path: str | None = None
        self.expression = ExpressionState()
        self.gaze = GazeState()
        self._t = 0.0
        self._face_bgr: np.ndarray | None = None
        self.config.identity_path.mkdir(parents=True, exist_ok=True)

    def create_from_photo(self, photo_path: str, identity_id: str) -> dict[str, Any]:
        path = Path(photo_path)
        if not path.is_file():
            raise FileNotFoundError(f"Foto non trovata: {photo_path}")

        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Impossibile leggere immagine: {photo_path}")

        self.identity_id = identity_id
        self.photo_path = str(path)
        self._face_bgr = self._normalize_face(img)

        out_dir = self.config.identity_path / identity_id
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "source.jpg"), self._face_bgr)
        (out_dir / "meta.txt").write_text(
            f"backend=mock\nsource={path}\n", encoding="utf-8"
        )
        return {
            "identity_id": identity_id,
            "backend": self.name,
            "source": str(path),
            "artifact_dir": str(out_dir),
        }

    def load_identity(self, identity_id: str) -> dict[str, Any]:
        out_dir = self.config.identity_path / identity_id
        source = out_dir / "source.jpg"
        if not source.is_file():
            raise FileNotFoundError(f"Identità avatar assente: {identity_id}")
        return self.create_from_photo(str(source), identity_id)

    def set_expression(self, expression: ExpressionState) -> None:
        self.expression = expression

    def set_gaze(self, gaze: GazeState) -> None:
        self.gaze = gaze

    def drive_from_image(self, driver_image_path: str) -> None:
        # Mock: varia leggermente l'espressione in base alla luminosità del driver
        img = cv2.imread(driver_image_path)
        if img is None:
            return
        mean = float(np.mean(img)) / 255.0
        self.expression = ExpressionState(
            jaw_open=0.15 * mean,
            smile=0.4 * (1.0 - abs(mean - 0.5) * 2),
            brow_raise=0.1 * mean,
        )

    def render(self) -> RenderFrame:
        w, h = self.config.render_width, self.config.render_height
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        # Atmosfera scura con gradiente (kiosk)
        for y in range(h):
            v = int(18 + 40 * (y / max(h - 1, 1)))
            canvas[y, :] = (v, v + 8, v + 16)

        cx, cy = w // 2, h // 2
        face_r = min(w, h) // 4
        self._t += 1.0 / max(self.config.default_fps, 1)

        # Testa
        cv2.circle(canvas, (cx, cy), face_r, (210, 190, 170), -1)

        # Occhi + gaze
        eye_y = cy - face_r // 4
        eye_dx = int(self.gaze.yaw * 40)
        eye_dy = int(self.gaze.pitch * 30)
        left_open = max(0.05, min(1.0, self.gaze.left_open * (1.0 - self.expression.eye_blink_l)))
        right_open = max(0.05, min(1.0, self.gaze.right_open * (1.0 - self.expression.eye_blink_r)))
        self._draw_eye(canvas, cx - face_r // 3 + eye_dx, eye_y + eye_dy, left_open)
        self._draw_eye(canvas, cx + face_r // 3 + eye_dx, eye_y + eye_dy, right_open)

        # Bocca (jaw + smile)
        mouth_w = int(face_r * (0.45 + 0.15 * self.expression.smile))
        mouth_h = int(face_r * (0.08 + 0.35 * self.expression.jaw_open))
        mouth_y = cy + face_r // 3
        cv2.ellipse(
            canvas,
            (cx, mouth_y),
            (mouth_w, max(mouth_h, 2)),
            0,
            0,
            360,
            (80, 40, 50),
            -1,
        )

        # Overlay foto identità se presente
        if self._face_bgr is not None:
            thumb = cv2.resize(self._face_bgr, (160, 160))
            canvas[20:180, 20:180] = thumb
            cv2.putText(
                canvas,
                self.identity_id or "avatar",
                (20, 205),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (230, 230, 230),
                2,
                cv2.LINE_AA,
            )

        # Micro-motion idle
        bob = int(math.sin(self._t * 2.0) * 3)
        if bob:
            m = np.float32([[1, 0, 0], [0, 1, bob]])
            canvas = cv2.warpAffine(canvas, m, (w, h), borderMode=cv2.BORDER_REPLICATE)

        return RenderFrame(
            image=canvas,
            fps_hint=float(self.config.default_fps),
            meta={"backend": self.name, "identity_id": self.identity_id},
        )

    def begin_speech(self, audio_path: str) -> None:
        self.expression = ExpressionState(
            jaw_open=0.45,
            smile=self.expression.smile,
            brow_raise=self.expression.brow_raise,
        )

    def end_speech(self) -> None:
        self.expression = ExpressionState(smile=0.1)

    @staticmethod
    def _normalize_face(img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, (512, 512))

    @staticmethod
    def _draw_eye(canvas: np.ndarray, x: int, y: int, openness: float) -> None:
        rx, ry = 22, max(2, int(14 * openness))
        cv2.ellipse(canvas, (x, y), (rx, ry), 0, 0, 360, (255, 255, 255), -1)
        cv2.circle(canvas, (x, y), 7, (40, 40, 40), -1)
