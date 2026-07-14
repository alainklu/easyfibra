#!/usr/bin/env python3
"""Genera un avatar da un'immagine o dalla telecamera (senza avviare il rendering).

Esempi:
    python scripts/generate_avatar.py --image foto_cliente.jpg --avatar-id cliente_042
    python scripts/generate_avatar.py --from-camera --avatar-id cliente_042
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from avatar_module.config import load_config
from avatar_module.generation import AvatarGenerator


def main() -> int:
    parser = argparse.ArgumentParser(description="Generazione avatar one-shot")
    parser.add_argument("--config", help="File YAML di configurazione")
    parser.add_argument("--image", help="Foto sorgente")
    parser.add_argument("--from-camera", action="store_true", help="Scatta dalla telecamera")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--avatar-id", help="Identificativo dell'avatar")
    args = parser.parse_args()

    if not args.image and not args.from_camera:
        parser.error("Specificare --image oppure --from-camera")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    generator = AvatarGenerator(config.generation)

    if args.from_camera:
        avatar = generator.capture_and_generate(
            camera_index=args.camera_index, avatar_id=args.avatar_id
        )
    else:
        avatar = generator.generate(args.image, avatar_id=args.avatar_id)

    print(f"Avatar generato: {avatar.avatar_id}")
    print(f"  Directory : {avatar.directory}")
    print(f"  Backend   : {avatar.backend}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
