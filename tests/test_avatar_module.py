"""Test protocollo messaggi e configurazione."""

import json

import pytest

from orchestrator.config import SystemConfig, load_config
from orchestrator.protocol import (
    AvatarCreatePayload,
    Message,
    MessageType,
    TtsAudioPayload,
)


class TestMessageProtocol:
    def test_message_serialization_roundtrip(self):
        msg = Message.create(
            MessageType.AVATAR_CREATE,
            {"image_path": "/tmp/face.jpg", "client_id": "user_001"},
            source="test",
        )
        restored = Message.from_bytes(msg.to_bytes())
        assert restored.type == MessageType.AVATAR_CREATE
        assert restored.payload["image_path"] == "/tmp/face.jpg"
        assert restored.source == "test"
        assert restored.correlation_id == msg.correlation_id

    def test_avatar_create_payload(self):
        payload = AvatarCreatePayload(image_path="/data/photo.jpg", client_id="c1")
        assert payload.force_rebuild is False

    def test_tts_audio_payload(self):
        payload = TtsAudioPayload(
            audio_path="/data/audio.wav",
            text="Ciao, come posso aiutarti?",
            sample_rate=22050,
            duration_ms=1500.0,
        )
        data = payload.model_dump()
        assert data["text"] == "Ciao, come posso aiutarti?"


class TestConfig:
    def test_default_config(self):
        config = SystemConfig()
        assert config.display.width == 3840
        assert config.display.height == 2160
        assert config.modules.avatar.engine == "gagavatar"

    def test_load_config_missing_file(self, tmp_path):
        config = load_config(tmp_path / "nonexistent.yaml")
        assert config.orchestrator.control_endpoint == "tcp://127.0.0.1:5555"

    def test_load_config_from_file(self, tmp_path):
        cfg_file = tmp_path / "test.yaml"
        cfg_file.write_text(
            "display:\n  width: 1920\n  height: 1080\n  fullscreen: false\n"
        )
        config = load_config(cfg_file)
        assert config.display.width == 1920
        assert config.display.fullscreen is False


class TestFaceTracker:
    def test_face_tracker_no_face(self):
        import numpy as np

        from modules.avatar.face_tracker import FaceTracker

        try:
            tracker = FaceTracker()
        except (RuntimeError, OSError) as exc:
            pytest.skip(f"MediaPipe non disponibile in questo ambiente: {exc}")

        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        result = tracker.process(blank)
        assert result.detected is False
        tracker.close()


class TestFallbackEngine:
    def test_create_and_render(self, tmp_path):
        import cv2
        import numpy as np

        from modules.avatar.service import FallbackAvatarEngine

        img_path = tmp_path / "test.jpg"
        cv2.imwrite(str(img_path), np.zeros((256, 256, 3), dtype=np.uint8) + 128)

        engine = FallbackAvatarEngine()
        engine.create_from_image(str(img_path), "test_client")
        assert engine.is_ready

        frame = engine.render_frame(expression_params={"blendshapes": {"jawOpen": 0.5}})
        assert frame is not None
        assert frame.shape == (256, 256, 3)


class TestLipSyncFallback:
    def test_audio_envelope(self, tmp_path):
        import numpy as np
        import soundfile as sf

        from modules.avatar.lip_sync import LipSyncEngine
        from orchestrator.config import LipSyncConfig

        audio_path = tmp_path / "test.wav"
        t = np.linspace(0, 1, 22050)
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)
        sf.write(str(audio_path), audio, 22050)

        engine = LipSyncEngine(LipSyncConfig(engine="none"))
        envelope = engine.get_audio_energy_envelope(str(audio_path), fps=25)
        assert len(envelope) > 0
        assert all(0 <= v <= 1 for v in envelope)
