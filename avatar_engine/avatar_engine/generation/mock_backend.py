"""Backend di generazione "mock": non produce un vero modello 3D Gaussian Splatting,
ma un asset fittizio con la stessa interfaccia degli altri backend.

Utile per:
- sviluppare/testare l'intera pipeline (capture -> generazione -> animazione ->
  lipsync -> transport -> rendering) senza GPU e senza i pesi di GAGAvatar/Wav2Lip;
- CI/test automatici;
- demo rapide con un renderer placeholder.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from avatar_engine.generation.base import AvatarAsset, AvatarGeneratorBackend, GenerationError


class MockAvatarGeneratorBackend(AvatarGeneratorBackend):
    name = "mock"

    def __init__(self, output_dir: str | Path = "./avatar_assets", *, min_face_size_px: int = 32) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.min_face_size_px = min_face_size_px

    def generate(self, image_bgr: np.ndarray, *, avatar_id: str | None = None) -> AvatarAsset:
        if image_bgr is None or image_bgr.size == 0:
            raise GenerationError("immagine vuota, impossibile generare l'avatar")
        h, w = image_bgr.shape[:2]
        if min(h, w) < self.min_face_size_px:
            raise GenerationError(
                f"immagine troppo piccola ({w}x{h}px): avvicinarsi alla telecamera "
                f"per l'acquisizione del volto"
            )

        avatar_id = avatar_id or self.new_avatar_id()
        asset_dir = self.output_dir / avatar_id
        asset_dir.mkdir(parents=True, exist_ok=True)

        source_image_path = asset_dir / "source.npy"
        np.save(source_image_path, image_bgr)

        model_path = asset_dir / "mock_model.json"
        model_path.write_text(
            json.dumps(
                {
                    "avatar_id": avatar_id,
                    "backend": self.name,
                    "image_shape": list(image_bgr.shape),
                    "generated_at": time.time(),
                },
                indent=2,
            )
        )

        return AvatarAsset(
            avatar_id=avatar_id,
            backend=self.name,
            model_path=model_path,
            source_image_path=source_image_path,
            asset_type="mock",
            metadata={"image_shape": list(image_bgr.shape)},
        )
