"""Adapter per Wav2Lip: lip-sync offline di massima qualita.

Uso previsto: generare clip video pre-renderizzate (video di presentazione,
messaggi registrati, screensaver parlanti) dove la latenza non conta.
Per il parlato live si usa `VisemeMapper` (real-time, senza GPU).

Richiede il repository Wav2Lip clonato (script scripts/download_models.sh)
e il checkpoint wav2lip_gan.pth. In alternativa e compatibile con il
pacchetto pip `lipsync`, se installato.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


class Wav2LipRunner:
    def __init__(
        self,
        checkpoint_path: str = "models/wav2lip/wav2lip_gan.pth",
        repo_dir: str = "third_party/Wav2Lip",
        device: str = "cuda",
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.repo_dir = Path(repo_dir)
        self.device = device

    def available(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        if (self.repo_dir / "inference.py").exists():
            return True
        try:
            import lipsync  # noqa: F401
            return True
        except ImportError:
            return False

    def sync(self, face_video: str | Path, audio: str | Path, output: str | Path) -> Path:
        """Applica il lip-sync di `audio` al volto in `face_video`.

        `face_video` puo essere un video o una immagine statica del volto.
        Ritorna il percorso del video generato.
        """
        face_video = Path(face_video)
        audio = Path(audio)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint Wav2Lip non trovato: {self.checkpoint_path}. "
                "Eseguire scripts/download_models.sh"
            )

        # Preferisce il pacchetto pip `lipsync` se installato (API piu semplice).
        try:
            from lipsync import LipSync

            engine = LipSync(
                model="wav2lip",
                checkpoint_path=str(self.checkpoint_path),
                device=self.device,
                nosmooth=True,
            )
            engine.sync(str(face_video), str(audio), str(output))
            return output
        except ImportError:
            pass

        if not (self.repo_dir / "inference.py").exists():
            raise FileNotFoundError(
                f"Repository Wav2Lip non trovato in {self.repo_dir}. "
                "Eseguire scripts/download_models.sh"
            )
        command = [
            sys.executable,
            str(self.repo_dir / "inference.py"),
            "--checkpoint_path", str(self.checkpoint_path),
            "--face", str(face_video),
            "--audio", str(audio),
            "--outfile", str(output),
        ]
        logger.info("Eseguo Wav2Lip: %s", " ".join(command))
        subprocess.run(command, check=True, cwd=self.repo_dir)
        return output
