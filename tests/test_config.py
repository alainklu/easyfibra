import pytest

from avatar_module.config import AvatarConfig, load_config


def test_defaults():
    config = load_config(None)
    assert isinstance(config, AvatarConfig)
    assert config.display.target_fps == 30
    assert config.comm.command_bind.startswith("tcp://")


def test_load_yaml_overrides(tmp_path):
    yaml_file = tmp_path / "avatar.yaml"
    yaml_file.write_text(
        "display:\n"
        "  fullscreen: false\n"
        "  background_color: [1, 2, 3]\n"
        "animation:\n"
        "  max_head_yaw_deg: 10\n"
        "log_level: DEBUG\n",
        encoding="utf-8",
    )
    config = load_config(yaml_file)
    assert config.display.fullscreen is False
    assert config.display.background_color == (1, 2, 3)
    assert config.animation.max_head_yaw_deg == 10
    assert config.log_level == "DEBUG"
    # I campi non toccati restano ai default.
    assert config.display.width == 1920


def test_unknown_key_raises(tmp_path):
    yaml_file = tmp_path / "bad.yaml"
    yaml_file.write_text("display:\n  larghezza: 10\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_config(yaml_file)


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("/percorso/inesistente.yaml")
