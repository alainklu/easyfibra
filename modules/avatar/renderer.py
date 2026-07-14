"""Renderer display per monitor 40\" (fullscreen OpenCV)."""

from __future__ import annotations

import logging
import time

import cv2
import numpy as np

from orchestrator.config import DisplayConfig

logger = logging.getLogger(__name__)


class AvatarRenderer:
    """Renderer real-time su display fullscreen (target 30+ FPS)."""

    def __init__(self, config: DisplayConfig | None = None):
        config = config or DisplayConfig()
        self.config = config
        self._window_name = "Humanoid Avatar"
        self._initialized = False
        self._frame_count = 0
        self._fps_start = time.time()
        self._current_fps = 0.0

    def initialize(self) -> None:
        if self._initialized:
            return
        cv2.namedWindow(self._window_name, cv2.WINDOW_NORMAL)
        if self.config.fullscreen:
            cv2.setWindowProperty(
                self._window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
            )
        cv2.resizeWindow(self._window_name, self.config.width, self.config.height)
        self._initialized = True
        logger.info(
            "Renderer inizializzato: %dx%d fullscreen=%s",
            self.config.width,
            self.config.height,
            self.config.fullscreen,
        )

    def render(self, frame: np.ndarray) -> bool:
        """
        Mostra frame su display. Ritorna False se l'utente chiude la finestra.
        """
        if not self._initialized:
            self.initialize()

        display_frame = self._fit_to_display(frame)
        display_frame = self._draw_hud(display_frame)
        cv2.imshow(self._window_name, display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            return False

        self._update_fps()
        return True

    def _fit_to_display(self, frame: np.ndarray) -> np.ndarray:
        """Scala frame mantenendo aspect ratio per monitor 40\"."""
        h, w = frame.shape[:2]
        target_w, target_h = self.config.width, self.config.height
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2
        canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
        return canvas

    def _draw_hud(self, frame: np.ndarray) -> np.ndarray:
        """Overlay HUD con FPS."""
        cv2.putText(
            frame,
            f"FPS: {self._current_fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )
        return frame

    def _update_fps(self) -> None:
        self._frame_count += 1
        elapsed = time.time() - self._fps_start
        if elapsed >= 1.0:
            self._current_fps = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_start = time.time()

    def close(self) -> None:
        if self._initialized:
            cv2.destroyWindow(self._window_name)
            self._initialized = False
