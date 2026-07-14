"""Rendering fullscreen su Ubuntu (OpenCV HighGUI / framebuffer)."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from modules.avatar.config import AvatarConfig

logger = logging.getLogger(__name__)


class KioskDisplay:
    WINDOW = "humanoid-avatar"

    def __init__(self, config: AvatarConfig) -> None:
        self.config = config
        self._opened = False
        self._headless = False

    def open(self) -> None:
        try:
            cv2.namedWindow(self.WINDOW, cv2.WINDOW_NORMAL)
            if self.config.fullscreen:
                cv2.setWindowProperty(
                    self.WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
                )
            else:
                cv2.resizeWindow(
                    self.WINDOW, self.config.render_width, self.config.render_height
                )
            self._opened = True
            logger.info(
                "Display kiosk pronto (%dx%d, ~%d\")",
                self.config.render_width,
                self.config.render_height,
                self.config.monitor_hint_inches,
            )
        except Exception as exc:
            # Ambiente senza DISPLAY (CI/server): modalità headless
            logger.warning("Display non disponibile (%s) — headless", exc)
            self._headless = True
            self._opened = True

    def show(self, frame_bgr: np.ndarray) -> bool:
        """Mostra frame. Ritorna False se l'utente ha richiesto exit (q/ESC)."""
        if not self._opened:
            self.open()
        if self._headless:
            return True
        view = frame_bgr
        if (
            frame_bgr.shape[1] != self.config.render_width
            or frame_bgr.shape[0] != self.config.render_height
        ):
            view = cv2.resize(
                frame_bgr,
                (self.config.render_width, self.config.render_height),
            )
        cv2.imshow(self.WINDOW, view)
        key = cv2.waitKey(1) & 0xFF
        return key not in (27, ord("q"))

    def close(self) -> None:
        if self._opened and not self._headless:
            cv2.destroyWindow(self.WINDOW)
        self._opened = False
