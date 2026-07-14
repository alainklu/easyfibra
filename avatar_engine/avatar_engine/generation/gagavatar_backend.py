"""Adapter per GAGAvatar (Generalizable and Animatable Gaussian Head Avatar, NeurIPS 2024).

Repo upstream: https://github.com/xg-chu/GAGAvatar

GAGAvatar ricostruisce un avatar 3D Gaussian della testa in un singolo forward
pass a partire da un'unica immagine ("one-shot"), con priors 3DMM per il
controllo delle espressioni e rendering in tempo reale.

Questo modulo NON vendorizza il codice di GAGAvatar (licenza/pesi separati):
lo invoca come processo esterno tramite lo script di inferenza del repo
clonato da ``scripts/setup_gagavatar.sh``. Questo mantiene il modulo avatar
100% open-source e disaccoppiato dagli aggiornamenti upstream del progetto.

Se in futuro si vuole evitare l'overhead del subprocess (es. per generazione
avatar molto frequente), si puo' sostituire l'implementazione di ``generate``
con un import diretto del pacchetto Python di GAGAvatar, mantenendo la stessa
interfaccia ``AvatarGeneratorBackend``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from avatar_engine.generation.base import AvatarAsset, AvatarGeneratorBackend, GenerationError


class GAGAvatarBackend(AvatarGeneratorBackend):
    name = "gagavatar"

    def __init__(
        self,
        repo_path: str | Path,
        checkpoint_path: str | Path,
        *,
        output_dir: str | Path = "./avatar_assets",
        device: str = "cuda",
        python_executable: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.repo_path = Path(repo_path)
        self.checkpoint_path = Path(checkpoint_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.python_executable = python_executable or sys.executable
        self.timeout_s = timeout_s

        if not self.repo_path.exists():
            raise GenerationError(
                f"repo GAGAvatar non trovato in {self.repo_path}. "
                f"Eseguire scripts/setup_gagavatar.sh per clonarlo e scaricare i pesi."
            )

    def generate(self, image_bgr: np.ndarray, *, avatar_id: str | None = None) -> AvatarAsset:
        import cv2

        avatar_id = avatar_id or self.new_avatar_id()
        asset_dir = self.output_dir / avatar_id
        asset_dir.mkdir(parents=True, exist_ok=True)

        source_image_path = asset_dir / "source.png"
        if not cv2.imwrite(str(source_image_path), image_bgr):
            raise GenerationError(f"impossibile salvare l'immagine sorgente in {source_image_path}")

        inference_script = self.repo_path / "inference.py"
        if not inference_script.exists():
            raise GenerationError(
                f"script di inferenza non trovato: {inference_script}. "
                f"Verificare la struttura del repo GAGAvatar clonato."
            )

        cmd = [
            self.python_executable,
            str(inference_script),
            "--image",
            str(source_image_path),
            "--checkpoint",
            str(self.checkpoint_path),
            "--output",
            str(asset_dir),
            "--device",
            self.device,
        ]
        try:
            result = subprocess.run(
                cmd, cwd=str(self.repo_path), capture_output=True, text=True, timeout=self.timeout_s
            )
        except subprocess.TimeoutExpired as exc:
            raise GenerationError(f"generazione GAGAvatar scaduta dopo {self.timeout_s}s") from exc
        except FileNotFoundError as exc:
            raise GenerationError(f"eseguibile Python non trovato: {self.python_executable}") from exc

        if result.returncode != 0:
            raise GenerationError(
                f"GAGAvatar ha fallito la generazione (exit={result.returncode}):\n"
                f"stdout={result.stdout}\nstderr={result.stderr}"
            )

        model_path = asset_dir / "avatar.pt"
        if not model_path.exists():
            candidates = sorted(asset_dir.glob("*.pt")) + sorted(asset_dir.glob("*.ply"))
            if not candidates:
                raise GenerationError(
                    f"nessun modello generato trovato in {asset_dir} dopo l'esecuzione di GAGAvatar"
                )
            model_path = candidates[0]

        return AvatarAsset(
            avatar_id=avatar_id,
            backend=self.name,
            model_path=model_path,
            source_image_path=source_image_path,
            asset_type="gagavatar_bundle",
            metadata={"checkpoint": str(self.checkpoint_path), "device": self.device},
        )
