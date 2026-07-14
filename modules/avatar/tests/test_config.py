from modules.avatar.config import load_config


def test_load_default_config():
    cfg = load_config("configs/avatar.yaml")
    assert cfg.backend == "mock"
    assert cfg.render_width == 1920
    assert cfg.ipc.bind_address.startswith("tcp://")
    assert cfg.lipsync.enabled is True
    assert cfg.tracking.eye_enabled is True


def test_missing_config_uses_defaults(tmp_path):
    cfg = load_config(tmp_path / "missing.yaml")
    assert cfg.backend == "mock"
    assert cfg.default_fps == 30
