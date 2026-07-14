#!/usr/bin/env python3
"""Demo dell'orchestratore: pilota il modulo avatar via ZeroMQ.

Con il modulo in esecuzione (scripts/run_avatar.py), questa demo:
1. verifica la connessione (ping)
2. scorre le espressioni disponibili
3. muove testa e sguardo manualmente, poi torna in automatico
4. simula il parlato con un tono modulato (lip-sync senza TTS reale)
5. se e presente un WAV (--wav), lo riproduce con lip-sync
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from avatar_module.integration import AvatarClient, TTSBridge
from avatar_module.state import EXPRESSION_PRESETS


def synthetic_speech(duration_s: float = 3.0, sample_rate: int = 16000):
    """PCM sintetico che imita l'inviluppo del parlato (per test senza TTS)."""
    rng = np.random.default_rng(7)
    t = 0.0
    chunk = 1024
    total = int(duration_s * sample_rate)
    produced = 0
    while produced < total:
        n = min(chunk, total - produced)
        base = np.arange(n) / sample_rate + t
        envelope = np.clip(np.sin(base * 2 * np.pi * 2.5), 0, 1)  # "sillabe" a 2.5 Hz
        carrier = np.sin(base * 2 * np.pi * rng.uniform(120, 260))
        noise = rng.normal(0, 0.15, n)
        pcm = (envelope * (0.7 * carrier + noise) * 12000).astype(np.int16)
        yield pcm
        produced += n
        t += n / sample_rate
        time.sleep(n / sample_rate)  # tempo reale, come farebbe un TTS in streaming


def main() -> int:
    parser = argparse.ArgumentParser(description="Demo client del modulo avatar")
    parser.add_argument("--wav", help="File WAV da riprodurre con lip-sync")
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    client = AvatarClient(
        command_addr=f"tcp://{args.host}:5590",
        event_addr=f"tcp://{args.host}:5591",
        audio_addr=f"tcp://{args.host}:5592",
    )

    print("Ping...", client.ping())

    print("Espressioni:")
    for name in EXPRESSION_PRESETS:
        print(f"  -> {name}")
        client.set_expression(name)
        time.sleep(1.5)
    client.set_expression("neutral")

    print("Controllo manuale testa/sguardo...")
    for yaw in (20, -20, 0):
        client.set_head_pose(yaw=yaw, pitch=0)
        client.set_gaze(x=-yaw / 35.0, y=0.0)
        time.sleep(1.0)
    client.set_head_pose(yaw=None, pitch=None)  # torna al tracking automatico
    client.set_gaze(x=None, y=None)

    bridge = TTSBridge(client, play_audio=False)
    if args.wav:
        print(f"Lip-sync da {args.wav}...")
        bridge.say_wav(args.wav)
    else:
        print("Lip-sync con parlato sintetico...")
        client.speak_start()
        for chunk in synthetic_speech():
            client.send_audio(chunk, sample_rate=16000)
        client.send_audio(b"", sample_rate=16000, final=True)

    print("Stato finale:", client.get_state()["expression"])
    client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
