"""Avatar-asset adapters.

GAGAvatar is not vendored here: its weights and the FLAME assets have separate
licence obligations.  Deployments select it explicitly through an adapter
command after reviewing those licences.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError


class AvatarAssetService:
    """Stores a consented portrait and produces a renderer-neutral manifest."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    async def create_from_photo(self, image: UploadFile) -> tuple[str, str]:
        if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(415, "Sono supportate solo immagini JPEG, PNG o WebP.")

        data = await image.read()
        if not data or len(data) > 12 * 1024 * 1024:
            raise HTTPException(413, "L'immagine deve pesare tra 1 byte e 12 MB.")

        avatar_id = str(uuid4())
        source_path = self.storage_dir / f"{avatar_id}.webp"
        try:
            with Image.open(__import__("io").BytesIO(data)) as portrait:
                portrait.verify()
            with Image.open(__import__("io").BytesIO(data)) as portrait:
                if portrait.width < 256 or portrait.height < 256:
                    raise HTTPException(422, "La foto deve essere almeno 256×256 pixel.")
                output = portrait.convert("RGB")
                output.thumbnail((2048, 2048))
                output.save(source_path, "WEBP", quality=92)
        except UnidentifiedImageError as error:
            raise HTTPException(422, "Il file non contiene un'immagine valida.") from error

        manifest = {
            "schema": "avatar-asset/v1",
            "source": source_path.name,
            "renderer": os.getenv("AVATAR_RENDERER", "placeholder"),
            "next_step": "Run the configured GAGAvatar adapter to create Gaussian splats.",
        }
        (self.storage_dir / f"{avatar_id}.json").write_text(json.dumps(manifest), encoding="utf-8")
        return avatar_id, f"/assets/{source_path.name}"

    def delete(self, asset_url: str) -> None:
        """Purge the portrait and its manifest when a session is deleted."""
        asset_name = Path(asset_url).name
        asset_id = Path(asset_name).stem
        (self.storage_dir / asset_name).unlink(missing_ok=True)
        (self.storage_dir / f"{asset_id}.json").unlink(missing_ok=True)
