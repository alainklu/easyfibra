import numpy as np
import pytest

from avatar_engine.config import GenerationConfig
from avatar_engine.generation import build_generator_backend
from avatar_engine.generation.base import GenerationError
from avatar_engine.generation.mock_backend import MockAvatarGeneratorBackend


def test_mock_backend_generates_asset(tmp_path):
    backend = MockAvatarGeneratorBackend(output_dir=tmp_path)
    image = (np.random.rand(200, 200, 3) * 255).astype(np.uint8)

    asset = backend.generate(image)

    assert asset.backend == "mock"
    assert asset.asset_type == "mock"
    assert asset.model_path.exists()
    assert asset.source_image_path.exists()
    assert asset.avatar_id in str(asset.model_path)


def test_mock_backend_respects_explicit_avatar_id(tmp_path):
    backend = MockAvatarGeneratorBackend(output_dir=tmp_path)
    image = (np.random.rand(200, 200, 3) * 255).astype(np.uint8)

    asset = backend.generate(image, avatar_id="cliente-42")

    assert asset.avatar_id == "cliente-42"
    assert (tmp_path / "cliente-42").exists()


def test_mock_backend_rejects_too_small_image(tmp_path):
    backend = MockAvatarGeneratorBackend(output_dir=tmp_path, min_face_size_px=64)
    tiny_image = (np.random.rand(10, 10, 3) * 255).astype(np.uint8)

    with pytest.raises(GenerationError):
        backend.generate(tiny_image)


def test_mock_backend_rejects_empty_image(tmp_path):
    backend = MockAvatarGeneratorBackend(output_dir=tmp_path)
    with pytest.raises(GenerationError):
        backend.generate(np.zeros((0, 0, 3), dtype=np.uint8))


def test_build_generator_backend_mock(tmp_path):
    config = GenerationConfig(backend="mock", output_dir=tmp_path)
    backend = build_generator_backend(config)
    assert isinstance(backend, MockAvatarGeneratorBackend)


def test_build_generator_backend_gagavatar_requires_paths(tmp_path):
    config = GenerationConfig(backend="gagavatar", output_dir=tmp_path)
    with pytest.raises(ValueError):
        build_generator_backend(config)


def test_build_generator_backend_unknown_raises(tmp_path):
    config = GenerationConfig(output_dir=tmp_path)
    object.__setattr__(config, "backend", "not_a_backend")
    with pytest.raises(ValueError):
        build_generator_backend(config)


def test_gagavatar_backend_raises_if_repo_missing(tmp_path):
    from avatar_engine.generation.gagavatar_backend import GAGAvatarBackend

    with pytest.raises(GenerationError):
        GAGAvatarBackend(
            repo_path=tmp_path / "does_not_exist",
            checkpoint_path=tmp_path / "ckpt.pt",
            output_dir=tmp_path,
        )
