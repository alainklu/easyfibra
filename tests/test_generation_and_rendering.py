import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from avatar_module.config import AvatarConfig, GenerationConfig
from avatar_module.generation import AvatarGenerator, GeneratedAvatar
from avatar_module.rendering.base import create_renderer
from avatar_module.state import AvatarState, BlendShapes, HeadPose


@pytest.fixture
def face_image(tmp_path):
    """Immagine sintetica con un "volto" (il rilevatore puo non trovarlo:
    il generatore deve comunque produrre un bundle con ritaglio centrale)."""
    image = np.full((480, 640, 3), 200, dtype=np.uint8)
    cv2.ellipse(image, (320, 240), (90, 120), 0, 0, 360, (150, 120, 100), -1)
    cv2.circle(image, (290, 210), 12, (30, 30, 30), -1)
    cv2.circle(image, (350, 210), 12, (30, 30, 30), -1)
    cv2.ellipse(image, (320, 290), (35, 15), 0, 0, 180, (60, 40, 40), 3)
    path = tmp_path / "cliente.png"
    cv2.imwrite(str(path), image)
    return path


@pytest.fixture
def generation_config(tmp_path):
    return GenerationConfig(backend="billboard", output_dir=str(tmp_path / "avatars"))


def test_generate_creates_bundle(face_image, generation_config):
    generator = AvatarGenerator(generation_config)
    avatar = generator.generate(face_image, avatar_id="test01")
    assert avatar.avatar_id == "test01"
    assert avatar.source_image.exists()
    assert (avatar.directory / "meta.json").exists()
    assert avatar.backend == "billboard"
    source = cv2.imread(str(avatar.source_image))
    assert source.shape == (512, 512, 3)


def test_generated_avatar_reload(face_image, generation_config):
    generator = AvatarGenerator(generation_config)
    generated = generator.generate(face_image, avatar_id="test02")
    reloaded = GeneratedAvatar.load(generated.directory)
    assert reloaded.avatar_id == "test02"
    assert reloaded.backend == "billboard"
    assert reloaded.source_image == generated.source_image


def test_gagavatar_backend_falls_back_without_repo(face_image, tmp_path):
    config = GenerationConfig(
        backend="gagavatar",
        gagavatar_repo=str(tmp_path / "non_esiste"),
        output_dir=str(tmp_path / "avatars"),
    )
    avatar = AvatarGenerator(config).generate(face_image, avatar_id="test03")
    assert avatar.backend == "billboard"  # degradazione controllata


def test_missing_image_raises(generation_config):
    with pytest.raises(FileNotFoundError):
        AvatarGenerator(generation_config).generate("/non/esiste.png")


def test_billboard_renderer_produces_frames(face_image, generation_config):
    generator = AvatarGenerator(generation_config)
    avatar = generator.generate(face_image, avatar_id="test04")

    config = AvatarConfig()
    config.generation = generation_config
    renderer = create_renderer(avatar, config)

    neutral = renderer.render(AvatarState())
    assert neutral.shape == (512, 512, 3)
    assert neutral.dtype == np.uint8

    talking = renderer.render(
        AvatarState(
            blendshapes=BlendShapes({"jawOpen": 0.9, "eyeBlinkLeft": 1.0}),
            head_pose=HeadPose(yaw=20, pitch=-10, roll=5),
        )
    )
    assert talking.shape == (512, 512, 3)
    # Lo stato animato deve produrre pixel diversi dal neutro.
    assert not np.array_equal(neutral, talking)
