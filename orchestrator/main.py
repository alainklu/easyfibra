"""Esempio orchestratore: biometrico → avatar → TTS/lipsync."""

from __future__ import annotations

import argparse
import logging
import time

from orchestrator.avatar_client import AvatarClient


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Orchestratore demo umanoide")
    parser.add_argument("--avatar-addr", default="tcp://127.0.0.1:5555")
    parser.add_argument("--photo", help="Foto cliente da telecamera/biometrico")
    parser.add_argument("--identity", default="cliente_demo")
    parser.add_argument("--audio", help="Audio TTS da sincronizzare")
    parser.add_argument("--expression-smile", type=float, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    with AvatarClient(args.avatar_addr) as client:
        pong = client.ping()
        logging.info("Avatar reachable: %s", pong)

        if args.photo:
            created = client.on_biometric_match(args.photo, args.identity)
            logging.info("Avatar creato/caricato: %s", created)

        if args.expression_smile is not None:
            logging.info("Set smile=%s", args.expression_smile)
            client.set_expression(smile=args.expression_smile, jaw_open=0.1)

        if args.audio:
            spoken = client.on_tts_audio(args.audio)
            logging.info("Lip-sync: %s", spoken)
            time.sleep(0.5)
            client.request("stop_speech")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
