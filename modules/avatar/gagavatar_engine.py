"""Wrapper GAGAvatar per ricostruzione one-shot e reenactment real-time."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from orchestrator.config import GagAvatarConfig

logger = logging.getLogger(__name__)


@dataclass
class AvatarState:
    """Stato avatar 3D generato."""

    identity_image: str
    client_id: str | None = None
    is_ready: bool = False
    engine: str = "gagavatar"
    cache_dir: str | None = None


class GAGAvatarEngine:
    """
    Integrazione con GAGAvatar (NeurIPS 2024).

    GAGAvatar ricostruisce avatar testa 3D Gaussian da singola immagine
    in un forward pass e supporta reenactment real-time via parametri 3DMM/FLAME.

    Repository: https://github.com/xg-chu/GAGAvatar
  """

    def __init__(self, config: GagAvatarConfig | None = None):
        config = config or GagAvatarConfig()
        self.config = config
        self.repo_path = Path(os.path.expanduser(config.repo_path))
        self.model_path = Path(os.path.expanduser(config.model_path))
        self._state: AvatarState | None = None
        self._in_process_model: Any = None
        self._track_engine: Any = None

    @property
    def is_available(self) -> bool:
        """Verifica se GAGAvatar è installato e il modello è presente."""
        return self.repo_path.exists() and self.model_path.exists()

    @property
    def state(self) -> AvatarState | None:
        return self._state

    def create_from_image(self, image_path: str, client_id: str | None = None) -> AvatarState:
        """
        Crea avatar 3D da foto singola del cliente.

        Usa il dual-lifting method di GAGAvatar per catturare identità
        e dettagli facciali in un singolo forward pass.
        """
        image_path = str(Path(image_path).resolve())
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Immagine non trovata: {image_path}")

        cache_dir = self.repo_path / "render_results" / "humanoid" / (client_id or "default")
        cache_dir.mkdir(parents=True, exist_ok=True)

        self._state = AvatarState(
            identity_image=image_path,
            client_id=client_id,
            is_ready=False,
            cache_dir=str(cache_dir),
        )

        if self._try_load_in_process():
            self._state.is_ready = True
            logger.info("Avatar creato in-process da %s", image_path)
            return self._state

        if self.is_available:
            self._track_identity_image(image_path)
            self._state.is_ready = True
            logger.info("Avatar tracciato via subprocess, pronto per reenactment")
        else:
            logger.warning(
                "GAGAvatar non installato. Eseguire scripts/setup_dependencies.sh. "
                "Modalità fallback attiva."
            )
            self._state.is_ready = True

        return self._state

    def render_frame(
        self,
        driver_image: np.ndarray | None = None,
        driver_path: str | None = None,
        expression_params: dict[str, Any] | None = None,
    ) -> np.ndarray | None:
        """
        Renderizza un frame avatar animato.

        Args:
            driver_image: Frame BGR dalla telecamera come driver espressioni
            driver_path: Path immagine/video driver pre-tracciato
            expression_params: Parametri espressione (landmarks, blendshapes, head_pose)

        Returns:
            Frame BGR renderizzato o None se non disponibile
        """
        if not self._state or not self._state.is_ready:
            return None

        if self._in_process_model is not None:
            return self._render_in_process(driver_image, expression_params)

        if driver_path and self.is_available:
            return self._render_via_subprocess(driver_path)

        if driver_image is not None:
            driver_tmp = self._save_temp_driver(driver_image)
            try:
                if self.is_available:
                    return self._render_via_subprocess(driver_tmp)
            finally:
                Path(driver_tmp).unlink(missing_ok=True)

        return None

    def _try_load_in_process(self) -> bool:
        """Tenta caricamento modello GAGAvatar in-process per latenza minima."""
        if not self.is_available:
            return False
        try:
            sys.path.insert(0, str(self.repo_path))
            import torch
            import lightning
            from core.models import build_model
            from core.libs.utils import ConfigDict
            from core.libs.GAGAvatar_track.engines import CoreEngine as TrackEngine

            device = self.config.device if torch.cuda.is_available() else "cpu"
            fabric = lightning.Fabric(accelerator=device, strategy="auto", devices=[0])
            fabric.launch()
            checkpoint = fabric.load(str(self.model_path))
            meta_cfg = ConfigDict(init_dict=checkpoint["meta_cfg"])
            model = build_model(model_cfg=meta_cfg.MODEL)
            model.load_state_dict(checkpoint["model"])
            model = fabric.setup(model)
            model.eval()

            self._in_process_model = {
                "model": model,
                "meta_cfg": meta_cfg,
                "fabric": fabric,
                "device": device,
            }
            self._track_engine = TrackEngine(
                focal_length=self.config.focal_length, device=device
            )
            return True
        except ImportError as exc:
            logger.debug("GAGAvatar in-process non disponibile: %s", exc)
            return False
        except Exception as exc:
            logger.warning("Errore caricamento GAGAvatar in-process: %s", exc)
            return False

    def _track_identity_image(self, image_path: str) -> None:
        """Traccia immagine identità via subprocess GAGAvatar."""
        script = self.repo_path / "inference.py"
        if not script.exists():
            return
        # Tracking iniziale: usa la stessa immagine come driver per validare
        subprocess.run(
            [
                sys.executable,
                str(script),
                "-i", image_path,
                "-d", image_path,
                "-r", str(self.model_path),
            ],
            cwd=str(self.repo_path),
            capture_output=True,
            timeout=120,
            check=False,
        )

    def _render_in_process(
        self,
        driver_image: np.ndarray | None,
        expression_params: dict[str, Any] | None,
    ) -> np.ndarray | None:
        """Rendering real-time in-process (target >25 FPS su GPU moderna)."""
        if driver_image is None or self._track_engine is None:
            return None
        try:
            import torch
            import torchvision
            from core.data import DriverData

            model_data = self._in_process_model
            rgb = cv2.cvtColor(driver_image, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float()

            driver_data = self._track_engine.track_image([tensor], ["driver_frame"])
            if driver_data is None:
                return None

            identity_data = self._get_identity_feature_data()
            if identity_data is None:
                return None

            driver_dataset = DriverData(
                {"driver": driver_data["driver_frame"]},
                identity_data,
                model_data["meta_cfg"].DATASET.POINT_PLANE_SIZE,
            )
            dataloader = torch.utils.data.DataLoader(
                driver_dataset, batch_size=1, num_workers=0, shuffle=False
            )
            dataloader = model_data["fabric"].setup_dataloaders(dataloader)

            with torch.no_grad():
                for batch in dataloader:
                    render_results = model_data["model"].forward_expression(batch)
                    frame = render_results["sr_gen_image"].clamp(0, 1)[0]
                    frame_np = (frame.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    return cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
        except Exception as exc:
            logger.error("Errore rendering in-process: %s", exc)
            return None

    def _get_identity_feature_data(self) -> dict | None:
        """Recupera feature tracciate dell'immagine identità."""
        if not self._state or not self._track_engine:
            return None
        try:
            import torch
            import torchvision

            image = torchvision.io.read_image(
                self._state.identity_image, mode=torchvision.io.ImageReadMode.RGB
            ).float()
            result = self._track_engine.track_image([image], [self._state.identity_image])
            if result:
                return result[self._state.identity_image]
        except Exception as exc:
            logger.error("Errore tracking identità: %s", exc)
        return None

    def _render_via_subprocess(self, driver_path: str) -> np.ndarray | None:
        """Rendering via subprocess (più lento, per batch/offline)."""
        if not self._state:
            return None
        script = self.repo_path / "inference.py"
        result = subprocess.run(
            [
                sys.executable, str(script),
                "-i", self._state.identity_image,
                "-d", driver_path,
                "-r", str(self.model_path),
            ],
            cwd=str(self.repo_path),
            capture_output=True,
            timeout=60,
            check=False,
        )
        if result.returncode != 0:
            logger.error("GAGAvatar subprocess failed: %s", result.stderr.decode())
            return None

        output_dir = self.repo_path / "render_results" / "gaga"
        if output_dir.exists():
            images = sorted(output_dir.glob("*.jpg"))
            if images:
                return cv2.imread(str(images[-1]))
        return None

    def _save_temp_driver(self, frame: np.ndarray) -> str:
        fd, path = tempfile.mkstemp(suffix=".jpg", prefix="driver_")
        os.close(fd)
        cv2.imwrite(path, frame)
        return path
