"""Output video sul monitor 40 pollici (finestra OpenCV fullscreen).

OpenCV highgui e sufficiente per un totem: nessun compositor di scena,
solo blit del frame renderizzato, con letterboxing per preservare le
proporzioni sul pannello 16:9.
"""

from __future__ import annotations

import logging

import numpy as np

from avatar_module.config import DisplayConfig

logger = logging.getLogger(__name__)


class Display:
    def __init__(self, config: DisplayConfig):
        self._config = config
        self._open = False

    def open(self) -> None:
        import cv2

        flags = cv2.WINDOW_NORMAL
        cv2.namedWindow(self._config.window_title, flags)
        if self._config.fullscreen:
            cv2.setWindowProperty(
                self._config.window_title,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN,
            )
        else:
            cv2.resizeWindow(
                self._config.window_title, self._config.width, self._config.height
            )
        self._open = True
        logger.info(
            "Display aperto: %dx%d fullscreen=%s",
            self._config.width, self._config.height, self._config.fullscreen,
        )

    def show(self, frame: np.ndarray) -> bool:
        """Mostra un frame; ritorna False se l'utente chiude (ESC/q)."""
        import cv2

        if not self._open:
            self.open()
        canvas = self._letterbox(frame)
        cv2.imshow(self._config.window_title, canvas)
        key = cv2.waitKey(1) & 0xFF
        return key not in (27, ord("q"))

    def _letterbox(self, frame: np.ndarray) -> np.ndarray:
        import cv2

        target_w, target_h = self._config.width, self._config.height
        h, w = frame.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        canvas[:] = self._config.background_color[::-1]  # RGB -> BGR
        x0 = (target_w - new_w) // 2
        y0 = (target_h - new_h) // 2
        canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
        return canvas

    def close(self) -> None:
        if self._open:
            import cv2

            cv2.destroyWindow(self._config.window_title)
            self._open = False
