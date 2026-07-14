"""Adapter per SplattingAvatar (CVPR 2024): avatar fotorealistici con Gaussian
Splatting embedded su una mesh triangolare, >300 FPS su GPU desktop.

Repo upstream: https://github.com/initialneil/SplattingAvatar

A differenza di GAGAvatar (one-shot da singola immagine), SplattingAvatar e'
pensato per essere addestrato su una breve sequenza video monoculare della
persona (qualche decina di secondi) per poi essere animato in tempo reale.
E' quindi un backend "a due fasi":

1. ``train_from_video`` (offline, alcuni minuti su GPU) crea l'avatar addestrato;
2. ``generate`` carica un avatar gia' addestrato e lo espone come ``AvatarAsset``
   per il resto della pipeline (animazione/rendering).

Come per GAGAvatar, l'integrazione avviene invocando gli script del repo
clonato da ``scripts/setup_splattingavatar.sh``, per non vendorizzare codice
di terze parti nel modulo avatar.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from avatar_engine.generation.base import AvatarAsset, AvatarGeneratorBackend, GenerationError


class SplattingAvatarBackend(AvatarGeneratorBackend):
    name = "splatting_avatar"

    def __init__(
        self,
        repo_path: str | Path,
        *,
        output_dir: str | Path = "./avatar_assets",
        device: str = "cuda",
        python_executable: str | None = None,
        train_timeout_s: float = 1800.0,
    ) -> None:
        self.repo_path = Path(repo_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.python_executable = python_executable or sys.executable
        self.train_timeout_s = train_timeout_s

        if not self.repo_path.exists():
            raise GenerationError(
                f"repo SplattingAvatar non trovato in {self.repo_path}. "
                f"Eseguire scripts/setup_splattingavatar.sh per clonarlo."
            )

    def train_from_video(self, video_path: str | Path, *, avatar_id: str | None = None) -> AvatarAsset:
        """Addestra un nuovo avatar da un breve video monoculare (fase offline)."""

        avatar_id = avatar_id or self.new_avatar_id()
        asset_dir = self.output_dir / avatar_id
        asset_dir.mkdir(parents=True, exist_ok=True)

        train_script = self.repo_path / "train.py"
        if not train_script.exists():
            raise GenerationError(f"script di training non trovato: {train_script}")

        cmd = [
            self.python_executable,
            str(train_script),
            "--video",
            str(video_path),
            "--output",
            str(asset_dir),
            "--device",
            self.device,
        ]
        try:
            result = subprocess.run(
                cmd, cwd=str(self.repo_path), capture_output=True, text=True, timeout=self.train_timeout_s
            )
        except subprocess.TimeoutExpired as exc:
            raise GenerationError(f"training SplattingAvatar scaduto dopo {self.train_timeout_s}s") from exc

        if result.returncode != 0:
            raise GenerationError(
                f"training SplattingAvatar fallito (exit={result.returncode}):\n"
                f"stdout={result.stdout}\nstderr={result.stderr}"
            )

        model_path = self._find_model(asset_dir)
        return AvatarAsset(
            avatar_id=avatar_id,
            backend=self.name,
            model_path=model_path,
            source_image_path=Path(video_path),
            asset_type="splatting_avatar_bundle",
            metadata={"device": self.device, "trained_from_video": str(video_path)},
        )

    def generate(self, image_bgr: np.ndarray, *, avatar_id: str | None = None) -> AvatarAsset:
        raise GenerationError(
            "SplattingAvatarBackend richiede un video di training (usare train_from_video). "
            "Per la generazione one-shot da singola immagine usare GAGAvatarBackend."
        )

    def load_trained(self, avatar_id: str) -> AvatarAsset:
        """Ricarica un avatar precedentemente addestrato da ``output_dir``."""

        asset_dir = self.output_dir / avatar_id
        if not asset_dir.exists():
            raise GenerationError(f"nessun avatar addestrato trovato per id={avatar_id!r} in {asset_dir}")
        return AvatarAsset(
            avatar_id=avatar_id,
            backend=self.name,
            model_path=self._find_model(asset_dir),
            source_image_path=asset_dir,
            asset_type="splatting_avatar_bundle",
            metadata={"device": self.device},
        )

    @staticmethod
    def _find_model(asset_dir: Path) -> Path:
        candidates = sorted(asset_dir.glob("*.ply")) + sorted(asset_dir.glob("*.pt"))
        if not candidates:
            raise GenerationError(f"nessun modello (.ply/.pt) trovato in {asset_dir}")
        return candidates[0]
