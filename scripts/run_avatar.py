#!/usr/bin/env python3
"""Avvia il modulo avatar (rendering + server ZeroMQ).

Esempi:
    python scripts/run_avatar.py --avatar-id cliente_042
    python scripts/run_avatar.py --image foto.jpg
    python scripts/run_avatar.py --config config/avatar.yaml --windowed
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from avatar_module.config import load_config
from avatar_module.engine import AvatarEngine
from avatar_module.generation import AvatarGenerator, GeneratedAvatar


def main() -> int:
    parser = argparse.ArgumentParser(description="Modulo avatar 3D")
    parser.add_argument("--config", help="File YAML di configurazione")
    parser.add_argument("--avatar-id", help="Carica un avatar gia generato")
    parser.add_argument("--image", help="Genera l'avatar da questa immagine e avvialo")
    parser.add_argument("--windowed", action="store_true", help="Finestra invece di fullscreen")
    parser.add_argument("--no-tracking", action="store_true", help="Disabilita la webcam di tracking")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.windowed:
        config.display.fullscreen = False
    if args.no_tracking:
        config.animation.face_tracking = False

    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    avatar = None
    if args.image:
        avatar = AvatarGenerator(config.generation).generate(args.image)
    elif args.avatar_id:
        directory = Path(config.generation.output_dir) / args.avatar_id
        avatar = GeneratedAvatar.load(directory)

    engine = AvatarEngine(config)
    signal.signal(signal.SIGTERM, lambda *_: engine.shutdown())
    signal.signal(signal.SIGINT, lambda *_: engine.shutdown())
    engine.run(avatar)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
