#!/usr/bin/env python3
"""Test veloce avatar 2D fallback — senza GAGAvatar/GPU."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.avatar.lip_sync import LipSyncEngine
from modules.avatar.service import FallbackAvatarEngine
from orchestrator.config import LipSyncConfig


def make_test_face(path: Path, size: int = 512) -> None:
    """Genera un volto stilizzato per il test."""
    img = np.full((size, size, 3), (220, 190, 170), dtype=np.uint8)  # pelle
    cx, cy = size // 2, size // 2

    # capelli
    cv2.ellipse(img, (cx, cy - 30), (size // 3, size // 3), 0, 180, 360, (40, 30, 20), -1)
    # viso
    cv2.ellipse(img, (cx, cy), (size // 4, size // 3), 0, 0, 360, (230, 200, 180), -1)
    # occhi
    cv2.circle(img, (cx - 55, cy - 30), 18, (255, 255, 255), -1)
    cv2.circle(img, (cx + 55, cy - 30), 18, (255, 255, 255), -1)
    cv2.circle(img, (cx - 55, cy - 30), 8, (30, 60, 120), -1)
    cv2.circle(img, (cx + 55, cy - 30), 8, (30, 60, 120), -1)
    # naso
    cv2.line(img, (cx, cy - 5), (cx, cy + 25), (180, 140, 120), 2)
    # bocca chiusa
    cv2.ellipse(img, (cx, cy + 70), (35, 8), 0, 0, 180, (150, 80, 80), 2)
    # etichetta
    cv2.putText(img, "TEST 2D", (cx - 70, size - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 60), 2)

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def make_test_audio(path: Path, duration: float = 1.5, sr: int = 22050) -> None:
    """Audio sintetico con impulsi per animare la bocca."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # impulsi ogni 0.25s
    envelope = (np.sin(2 * np.pi * 4 * t) > 0).astype(np.float32)
    audio = envelope * 0.4 * np.sin(2 * np.pi * 220 * t)
    sf.write(str(path), audio, sr)


def main() -> int:
    out_dir = ROOT / "data" / "test_2d"
    out_dir.mkdir(parents=True, exist_ok=True)

    identity = out_dir / "identity.jpg"
    audio = out_dir / "tts_test.wav"
    make_test_face(identity)
    make_test_audio(audio)

    engine = FallbackAvatarEngine()
    engine.create_from_image(str(identity), client_id="test_2d")

    lip = LipSyncEngine(LipSyncConfig(engine="none"))
    envelope = lip.get_audio_energy_envelope(str(audio), fps=10)

    frames_dir = out_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    print("=== Test avatar 2D fallback ===")
    print(f"Identità: {identity}")
    print(f"Audio:    {audio}")
    print(f"Output:   {frames_dir}/")
    print()

    for i, mouth_open in enumerate(envelope[:10]):
        yaw = 15 * np.sin(i * 0.6)
        pitch = 5 * np.cos(i * 0.4)
        frame = engine.render_frame(
            expression_params={
                "head_pose": {"yaw": float(yaw), "pitch": float(pitch), "roll": 0.0},
                "blendshapes": {
                    "jawOpen": float(mouth_open),
                    "mouthSmile": 0.3 if i % 3 == 0 else 0.0,
                },
            }
        )
        if frame is None:
            print(f"Frame {i}: ERRORE")
            continue

        # overlay lip-sync fallback
        h, w = frame.shape[:2]
        if mouth_open > 0.05:
            cv2.ellipse(
                frame,
                (w // 2, int(h * 0.72)),
                (int(w * 0.05 * (1 + mouth_open)), int(h * 0.015 * (1 + mouth_open * 2))),
                0, 0, 360, (120, 60, 60), -1,
            )

        out_path = frames_dir / f"frame_{i:02d}.jpg"
        cv2.imwrite(str(out_path), frame)
        print(f"Frame {i:02d}: yaw={yaw:+.1f}° mouth={mouth_open:.2f} -> {out_path.name}")

    # collage finale
    thumbs = []
    for p in sorted(frames_dir.glob("frame_*.jpg"))[:5]:
        thumbs.append(cv2.resize(cv2.imread(str(p)), (200, 200)))
    if thumbs:
        collage = np.hstack(thumbs)
        collage_path = out_dir / "collage.jpg"
        cv2.imwrite(str(collage_path), collage)
        print()
        print(f"Collage: {collage_path}")

    print()
    print("OK — test 2D completato.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
