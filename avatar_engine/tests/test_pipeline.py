import numpy as np
import pytest

from avatar_engine.config import AvatarEngineConfig, GenerationConfig, RenderingConfig
from avatar_engine.generation.base import GenerationError
from avatar_engine.generation.mock_backend import MockAvatarGeneratorBackend
from avatar_engine.integrations.biometric_client import BiometricIdentity
from avatar_engine.integrations.tts_client import InProcessTtsAudioSource, TtsAudioChunk
from avatar_engine.lipsync.viseme_lipsync import RealtimeVisemeLipsync
from avatar_engine.pipeline import AvatarPipeline
from avatar_engine.rendering.base import RendererBackend


class RecordingRenderer(RendererBackend):
    """Renderer fittizio che registra le chiamate, usato per ispezionare la pipeline."""

    name = "recording"

    def __init__(self) -> None:
        self.loaded_assets = []
        self.pushed_states = []
        self.closed = False

    def load_avatar(self, asset):
        self.loaded_assets.append(asset)

    def push_state(self, state_message):
        self.pushed_states.append(state_message)

    def close(self):
        self.closed = True


@pytest.fixture
def pipeline(tmp_path):
    config = AvatarEngineConfig(
        generation=GenerationConfig(backend="mock", output_dir=tmp_path),
        rendering=RenderingConfig(backend="null"),
    )
    renderer = RecordingRenderer()
    generator = MockAvatarGeneratorBackend(output_dir=tmp_path)
    lipsync = RealtimeVisemeLipsync(config.lipsync)
    pipe = AvatarPipeline(config, generator=generator, renderer=renderer, lipsync_backend=lipsync)
    yield pipe
    pipe.close()


def test_enroll_from_image_loads_avatar_into_renderer(pipeline):
    image = (np.random.rand(200, 200, 3) * 255).astype(np.uint8)
    asset = pipeline.enroll_from_image(image)

    assert pipeline.current_asset is asset
    assert pipeline.renderer.loaded_assets == [asset]
    assert pipeline.state.avatar_id == asset.avatar_id


def test_enroll_from_image_propagates_generation_errors(pipeline):
    with pytest.raises(GenerationError):
        pipeline.enroll_from_image(np.zeros((0, 0, 3), dtype=np.uint8))


def test_tick_publishes_state_to_renderer(pipeline):
    msg = pipeline.tick(timestamp=0.0)
    assert pipeline.renderer.pushed_states == [msg]
    assert msg.seq == 1


def test_set_expression_is_reflected_after_tick(pipeline):
    pipeline.set_expression("happy", 1.0, duration=0.0, timestamp=0.0)
    msg = pipeline.tick(timestamp=0.01)
    assert msg.blendshapes["happy"] == pytest.approx(1.0, abs=1e-3)


def test_gaze_target_is_reflected_after_tick(pipeline):
    for t in [i * 0.02 for i in range(60)]:
        pipeline.set_gaze_target(0.5, -0.5)
        msg = pipeline.tick(timestamp=t)
    assert msg.gaze_x == pytest.approx(0.5, abs=0.15)
    assert msg.gaze_y == pytest.approx(-0.5, abs=0.15)


def test_process_tts_audio_chunk_updates_mouth_open_and_speaking_flag(pipeline):
    loud_samples = (np.sin(np.linspace(0, 20, 320)) * 0.9).astype(np.float32)
    chunk = TtsAudioChunk(samples=loud_samples, sample_rate=16000, timestamp=0.0)

    assert pipeline.is_speaking_at(0.0) is False
    mouth_open = pipeline.process_tts_audio_chunk(chunk)
    assert mouth_open > 0.0
    assert pipeline.is_speaking_at(0.1) is True
    assert pipeline.is_speaking_at(1000.0) is False


def test_tick_closes_mouth_when_not_speaking(pipeline):
    loud_samples = (np.sin(np.linspace(0, 20, 320)) * 0.9).astype(np.float32)
    chunk = TtsAudioChunk(samples=loud_samples, sample_rate=16000, timestamp=0.0)
    pipeline.process_tts_audio_chunk(chunk, timestamp=0.0)
    assert pipeline.state.mouth_open > 0.0

    # dopo il timeout di silenzio (simulato avanzando il timestamp del tick)
    msg = pipeline.tick(timestamp=1000.0)
    assert msg.mouth_open == 0.0


def test_tts_source_is_polled_during_tick(pipeline):
    tts_source = InProcessTtsAudioSource()
    pipeline.tts_source = tts_source
    loud_samples = (np.sin(np.linspace(0, 20, 320)) * 0.9).astype(np.float32)
    tts_source.push(TtsAudioChunk(samples=loud_samples, sample_rate=16000, timestamp=0.0))

    msg = pipeline.tick(timestamp=0.0)
    assert msg.mouth_open > 0.0


def test_handle_biometric_identity_sets_gaze_and_triggers_callback(pipeline):
    called_with = []

    def on_recognized(identity):
        called_with.append(identity)
        return None

    pipeline.on_person_recognized = on_recognized
    identity = BiometricIdentity(
        timestamp=0.0, person_id="p1", confidence=0.9, is_known=True, track_position=(0.3, 0.4)
    )
    pipeline.handle_biometric_identity(identity)

    assert called_with == [identity]
    assert pipeline._gaze_override.x == 0.3
    assert pipeline._gaze_override.y == 0.4


def test_handle_biometric_identity_loads_avatar_from_callback(pipeline, tmp_path):
    generator = MockAvatarGeneratorBackend(output_dir=tmp_path)
    known_asset = generator.generate((np.random.rand(200, 200, 3) * 255).astype(np.uint8), avatar_id="known-person")

    pipeline.on_person_recognized = lambda identity: known_asset
    identity = BiometricIdentity(timestamp=0.0, person_id="known-person", confidence=0.99, is_known=True)
    pipeline.handle_biometric_identity(identity)

    assert pipeline.current_asset is known_asset
    assert pipeline.renderer.loaded_assets[-1] is known_asset


def test_reset_pose_clears_head_and_gaze(pipeline):
    pipeline.set_gaze_target(0.9, 0.9)
    for t in [i * 0.02 for i in range(30)]:
        pipeline.tick(timestamp=t)
    pipeline.clear_gaze_target()
    pipeline.reset_pose()
    msg = pipeline.tick(timestamp=100.0)
    assert msg.gaze_x == pytest.approx(0.0, abs=1e-6)
    assert msg.gaze_y == pytest.approx(0.0, abs=1e-6)


def test_start_stop_runs_background_loop(pipeline):
    pipeline.start()
    try:
        import time

        time.sleep(0.2)
        assert len(pipeline.renderer.pushed_states) > 0
    finally:
        pipeline.stop()


def test_close_stops_loop_and_closes_renderer(pipeline):
    pipeline.start()
    pipeline.close()
    assert pipeline.renderer.closed is True
