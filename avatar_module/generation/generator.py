"""Generazione dell'avatar 3D da una singola immagine (foto del cliente).

Backend principale: GAGAvatar (NeurIPS 2024, https://github.com/xg-chu/GAGAvatar)
- ricostruzione one-shot in un singolo forward pass
- 3D Gaussian Splatting generalizzabile, reenactment real-time
- controllo espressioni tramite parametri FLAME (3DMM)

La generazione produce un "bundle" su disco riutilizzabile ad ogni avvio:
- source.png            immagine sorgente ritagliata sul volto
- features.pt           feature 3D Gaussian estratte da GAGAvatar (se backend gagavatar)
- meta.json             metadati (backend, data, dimensioni)

Backend `billboard`: fallback senza GPU che usa solo la foto ritagliata;
il rendering 2.5D e gestito da avatar_module/rendering/billboard.py.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from avatar_module.config import GenerationConfig

logger = logging.getLogger(__name__)


@dataclass
class GeneratedAvatar:
    """Riferimenti su disco a un avatar generato."""

    avatar_id: str
    directory: Path
    source_image: Path
    features_file: Path | None
    backend: str

    @classmethod
    def load(cls, directory: str | Path) -> "GeneratedAvatar":
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        features = directory / "features.pt"
        return cls(
            avatar_id=meta["avatar_id"],
            directory=directory,
            source_image=directory / "source.png",
            features_file=features if features.exists() else None,
            backend=meta["backend"],
        )


class AvatarGenerator:
    def __init__(self, config: GenerationConfig):
        self._config = config

    def generate(self, image_path: str | Path, avatar_id: str | None = None) -> GeneratedAvatar:
        """Genera l'avatar dalla foto e salva il bundle in output_dir."""
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Immagine non trovata: {image_path}")
        avatar_id = avatar_id or f"avatar_{int(time.time())}"
        out_dir = Path(self._config.output_dir) / avatar_id
        out_dir.mkdir(parents=True, exist_ok=True)

        source = self._crop_face(image_path, out_dir / "source.png")

        features_file: Path | None = None
        backend = self._config.backend
        if backend == "gagavatar":
            try:
                features_file = self._extract_gagavatar_features(source, out_dir)
            except Exception as exc:
                logger.warning(
                    "GAGAvatar non disponibile (%s): uso backend billboard", exc
                )
                backend = "billboard"

        meta = {
            "avatar_id": avatar_id,
            "backend": backend,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "image_size": self._config.image_size,
            "source_original": str(image_path),
        }
        (out_dir / "meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        logger.info("Avatar %s generato in %s (backend=%s)", avatar_id, out_dir, backend)
        return GeneratedAvatar(
            avatar_id=avatar_id,
            directory=out_dir,
            source_image=source,
            features_file=features_file,
            backend=backend,
        )

    def capture_and_generate(
        self, camera_index: int = 0, avatar_id: str | None = None
    ) -> GeneratedAvatar:
        """Scatta una foto dalla telecamera e genera l'avatar.

        Attende che un volto sia stabilmente inquadrato prima di scattare.
        """
        import cv2

        from avatar_module.vision import FaceDetector

        capture = cv2.VideoCapture(camera_index)
        if not capture.isOpened():
            raise RuntimeError(f"Telecamera {camera_index} non disponibile")
        detector = FaceDetector()
        try:
            stable_frames = 0
            best_frame = None
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                ok, frame = capture.read()
                if not ok:
                    continue
                if not detector.available or detector.detect(frame) is not None:
                    stable_frames += 1
                    best_frame = frame
                    if stable_frames >= 10:  # ~1/3 di secondo di volto stabile
                        break
                else:
                    stable_frames = 0
            if best_frame is None:
                raise RuntimeError("Nessun volto rilevato entro il timeout")
        finally:
            capture.release()

        tmp = Path(self._config.output_dir) / "_capture.png"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp), best_frame)
        try:
            return self.generate(tmp, avatar_id=avatar_id)
        finally:
            tmp.unlink(missing_ok=True)

    # -- Interni --------------------------------------------------------------

    def _crop_face(self, image_path: Path, out_path: Path) -> Path:
        """Ritaglia il volto con margine e ridimensiona a image_size."""
        import cv2

        from avatar_module.vision import FaceDetector

        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Immagine non leggibile: {image_path}")
        face = FaceDetector().detect(image)
        size = self._config.image_size
        if face is not None:
            x, y, w, h = face
            # Margine ampio: GAGAvatar si aspetta testa+spalle, non solo il volto.
            margin = int(max(w, h) * 0.75)
            x0 = max(0, x - margin)
            y0 = max(0, y - margin)
            x1 = min(image.shape[1], x + w + margin)
            y1 = min(image.shape[0], y + h + margin)
            image = image[y0:y1, x0:x1]
        else:
            logger.warning(
                "Nessun volto rilevato in %s: uso ritaglio centrale", image_path
            )
            h, w = image.shape[:2]
            side = min(h, w)
            image = image[(h - side) // 2 : (h + side) // 2, (w - side) // 2 : (w + side) // 2]
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_path), image)
        return out_path

    def _extract_gagavatar_features(self, source: Path, out_dir: Path) -> Path:
        """Estrae le feature 3D Gaussian one-shot con GAGAvatar.

        Richiede il repo GAGAvatar clonato e il checkpoint scaricato
        (scripts/download_models.sh). L'estrazione avviene una sola volta
        per cliente; il reenactment per-frame e in rendering/gaussian.py.
        """
        import sys

        repo = Path(self._config.gagavatar_repo)
        checkpoint = Path(self._config.checkpoint_path)
        if not repo.exists():
            raise FileNotFoundError(f"Repo GAGAvatar non trovato: {repo}")
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint GAGAvatar non trovato: {checkpoint}")

        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        import torch

        from avatar_module.rendering.gaussian import load_gagavatar_model

        device = self._config.device if torch.cuda.is_available() else "cpu"
        model, engines = load_gagavatar_model(repo, checkpoint, device)

        # Tracking FLAME dell'immagine sorgente (shape, expression, pose) e
        # forward one-shot del ramo di lifting per ottenere i punti Gaussian.
        source_data = engines["track_image"](str(source))
        with torch.no_grad():
            features = model.forward_expression_bases(source_data)
        features_file = out_dir / "features.pt"
        torch.save(
            {"features": features, "source_data": source_data}, features_file
        )
        return features_file
