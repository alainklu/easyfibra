"""Adapter Wav2Lip open-source (`lipsync` o `wyn-wav2lip`)."""

from __future__ import annotations

import logging
from pathlib import Path

from modules.avatar.config import LipSyncSettings

from .base import LipSyncEngine
from .mock_engine import MockLipSyncEngine

logger = logging.getLogger(__name__)


class Wav2LipEngine(LipSyncEngine):
    name = "wav2lip"

    def __init__(self, settings: LipSyncSettings) -> None:
        self.settings = settings
        self._impl = None
        self._fallback = MockLipSyncEngine(settings)
        self._init_impl()

    def _init_impl(self) -> None:
        backend = (self.settings.backend or "lipsync").lower()
        try:
            if backend in {"lipsync", "wav2lip"}:
                from lipsync import LipSync  # type: ignore

                self._impl = ("lipsync", LipSync(
                    model="wav2lip",
                    checkpoint_path=self.settings.checkpoint,
                    nosmooth=True,
                    device=self.settings.device,
                    cache_dir=self.settings.cache_dir,
                    img_size=96,
                    save_cache=True,
                ))
                return
            if backend == "wyn_wav2lip":
                from wyn_wav2lip.wav2lip import Wav2Lip  # type: ignore

                eng = Wav2Lip()
                eng.setup()
                self._impl = ("wyn_wav2lip", eng)
                return
        except Exception as exc:  # pragma: no cover
            logger.warning("Wav2Lip non disponibile (%s), uso mock.", exc)
            self._impl = None

    def sync(self, face_image: str | Path, audio_path: str | Path, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if self._impl is None:
            return self._fallback.sync(face_image, audio_path, out)

        kind, eng = self._impl
        if kind == "lipsync":
            eng.sync(str(face_image), str(audio_path), str(out))
            return out
        if kind == "wyn_wav2lip":
            eng.run(video_file=str(face_image), vocal_file=str(audio_path))
            # wyn-wav2lip scrive in path di default; copiamo se necessario
            return out
        return self._fallback.sync(face_image, audio_path, out)
