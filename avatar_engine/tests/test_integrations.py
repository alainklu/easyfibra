import time

import numpy as np

from avatar_engine.config import IntegrationConfig
from avatar_engine.integrations.biometric_client import ZmqBiometricIdentitySource
from avatar_engine.integrations.tts_client import (
    InProcessTtsAudioSource,
    TtsAudioChunk,
    ZmqTtsAudioSource,
    decode_pcm_base64,
    encode_pcm_base64,
)
from avatar_engine.transport.protocol import BiometricIdentityMessage, TtsAudioChunkMessage


def test_pcm_base64_roundtrip():
    samples = np.array([0.1, -0.2, 0.3, -1.0, 1.0], dtype=np.float32)
    encoded = encode_pcm_base64(samples)
    decoded = decode_pcm_base64(encoded)
    assert np.allclose(decoded, samples, atol=1e-6)


def test_in_process_tts_audio_source_push_poll():
    source = InProcessTtsAudioSource()
    assert source.poll() is None

    chunk = TtsAudioChunk(samples=np.zeros(10, dtype=np.float32), sample_rate=16000, timestamp=1.0)
    source.push(chunk)
    received = source.poll()
    assert received is chunk
    assert source.poll() is None


def test_zmq_tts_audio_source_decodes_messages():
    from avatar_engine.transport.zmq_bus import _Publisher

    config = IntegrationConfig(tts_audio_sub_endpoint="tcp://127.0.0.1:*")
    raw_pub = _Publisher(config.tts_audio_sub_endpoint, TtsAudioChunkMessage)
    config = IntegrationConfig(tts_audio_sub_endpoint=raw_pub.resolved_endpoint)

    source = ZmqTtsAudioSource(config)
    try:
        time.sleep(0.2)
        samples = np.array([0.5, -0.5], dtype=np.float32)
        message = TtsAudioChunkMessage(
            seq=1, timestamp=42.0, sample_rate=22050, pcm_base64=encode_pcm_base64(samples), is_final=True
        )

        deadline = time.monotonic() + 3.0
        chunk = None
        while time.monotonic() < deadline and chunk is None:
            raw_pub.send(message, config.tts_topic)
            chunk = source.poll()

        assert chunk is not None
        assert chunk.sample_rate == 22050
        assert chunk.is_final is True
        assert np.allclose(chunk.samples, samples)
    finally:
        source.close()
        raw_pub.close()


def test_zmq_biometric_identity_source_decodes_messages():
    from avatar_engine.transport.zmq_bus import _Publisher

    raw_pub = _Publisher("tcp://127.0.0.1:*", BiometricIdentityMessage)
    config = IntegrationConfig(biometric_sub_endpoint=raw_pub.resolved_endpoint)

    source = ZmqBiometricIdentitySource(config)
    try:
        time.sleep(0.2)
        message = BiometricIdentityMessage(
            timestamp=1.0, person_id="p1", confidence=0.8, is_known=True, track_x=0.2, track_y=-0.3
        )

        deadline = time.monotonic() + 3.0
        identity = None
        while time.monotonic() < deadline and identity is None:
            raw_pub.send(message, config.biometric_topic)
            identity = source.poll()

        assert identity is not None
        assert identity.person_id == "p1"
        assert identity.track_position == (0.2, -0.3)
    finally:
        source.close()
        raw_pub.close()
