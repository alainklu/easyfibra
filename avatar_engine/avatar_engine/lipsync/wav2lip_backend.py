"""Adapter offline per Wav2Lip.

Repo upstream: https://github.com/Rudrabha/Wav2Lip
(package pip alternativi citati nel brief: ``wyn-wav2lip``, ``lipsync``).

Wav2Lip genera un video con le labbra sincronizzate a partire da un audio e
un volto/video sorgente. E' un modello frame-by-frame che richiede l'intera
clip audio in anticipo: per questo motivo qui e' esposto come backend
**offline** (``render_offline``), da usare per contenuti pre-registrati
(video di benvenuto, annunci) e NON per il dialogo interattivo realtime, per
il quale il modulo usa invece :class:`avatar_engine.lipsync.viseme_lipsync.RealtimeVisemeLipsync`.

Strategia di integrazione (in ordine di preferenza):
1. Se il pacchetto pip ``lipsync`` e' installato, lo si usa direttamente (API Python).
2. Altrimenti si invoca lo script ``inference.py`` del repo clonato da
   ``scripts/setup_wav2lip.sh`` come subprocess.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from avatar_engine.config import LipsyncConfig
from avatar_engine.lipsync.base import LipsyncError, OfflineLipsyncBackend

_QUALITY_TO_WAV2LIP_MODEL = {
    "fast": "wav2lip",
    "improved": "wav2lip_gan",
    "enhanced": "wav2lip_gan",  # + upscaling GFPGAN applicato come post-processing separato
}


class Wav2LipBackend(OfflineLipsyncBackend):
    name = "wav2lip"

    def __init__(
        self,
        *,
        repo_path: str | Path | None = None,
        config: LipsyncConfig | None = None,
        python_executable: str | None = None,
        timeout_s: float = 300.0,
    ) -> None:
        self.repo_path = Path(repo_path) if repo_path else None
        self.config = config or LipsyncConfig()
        self.python_executable = python_executable or sys.executable
        self.timeout_s = timeout_s

    def render_offline(
        self, *, face_source: str | Path, audio_path: str | Path, output_path: str | Path
    ) -> Path:
        try:
            return self._render_with_pip_package(face_source, audio_path, output_path)
        except ImportError:
            return self._render_with_repo_subprocess(face_source, audio_path, output_path)

    def _render_with_pip_package(
        self, face_source: str | Path, audio_path: str | Path, output_path: str | Path
    ) -> Path:
        from lipsync import LipSync  # type: ignore[import-not-found]

        model = _QUALITY_TO_WAV2LIP_MODEL.get(self.config.wav2lip_quality, "wav2lip_gan")
        checkpoint = str(self.config.wav2lip_checkpoint) if self.config.wav2lip_checkpoint else model
        lip = LipSync(model=checkpoint)
        lip.sync(str(face_source), str(audio_path), str(output_path))
        result = Path(output_path)
        if not result.exists():
            raise LipsyncError(f"il pacchetto 'lipsync' non ha prodotto il file di output {result}")
        return result

    def _render_with_repo_subprocess(
        self, face_source: str | Path, audio_path: str | Path, output_path: str | Path
    ) -> Path:
        if self.repo_path is None or not self.repo_path.exists():
            raise LipsyncError(
                "backend Wav2Lip non disponibile: installare il pacchetto pip 'lipsync' "
                "oppure clonare il repo con scripts/setup_wav2lip.sh e passare repo_path"
            )

        inference_script = self.repo_path / "inference.py"
        if not inference_script.exists():
            raise LipsyncError(f"script di inferenza non trovato: {inference_script}")

        checkpoint = self.config.wav2lip_checkpoint or (self.repo_path / "checkpoints" / "wav2lip_gan.pth")
        cmd = [
            self.python_executable,
            str(inference_script),
            "--checkpoint_path",
            str(checkpoint),
            "--face",
            str(face_source),
            "--audio",
            str(audio_path),
            "--outfile",
            str(output_path),
        ]
        try:
            result = subprocess.run(
                cmd, cwd=str(self.repo_path), capture_output=True, text=True, timeout=self.timeout_s
            )
        except subprocess.TimeoutExpired as exc:
            raise LipsyncError(f"generazione Wav2Lip scaduta dopo {self.timeout_s}s") from exc

        if result.returncode != 0:
            raise LipsyncError(
                f"Wav2Lip ha fallito la generazione (exit={result.returncode}):\n"
                f"stdout={result.stdout}\nstderr={result.stderr}"
            )

        output = Path(output_path)
        if not output.exists():
            raise LipsyncError(f"Wav2Lip non ha prodotto il file di output atteso: {output}")
        return output
