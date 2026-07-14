"""CLI: python -m modules.avatar --config configs/avatar.yaml"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time

from modules.avatar.config import load_config
from modules.avatar.service import AvatarService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Servizio avatar 3D umanoide")
    parser.add_argument("--config", default="configs/avatar.yaml")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--no-ipc", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    config = load_config(args.config)
    service = AvatarService(config)

    def _shutdown(signum, frame):  # noqa: ARG001
        logging.info("Shutdown segnale %s", signum)
        service.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    service.start(enable_display=not args.no_display, enable_ipc=not args.no_ipc)
    logging.info(
        "Avatar in ascolto REP=%s PUB=%s",
        config.ipc.bind_address,
        config.ipc.pub_address,
    )
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        service.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
