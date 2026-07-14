import subprocess
import sys

import numpy as np


def test_enroll_command_generates_mock_asset(tmp_path):
    import cv2

    image_path = tmp_path / "face.png"
    image = (np.random.rand(200, 200, 3) * 255).astype(np.uint8)
    cv2.imwrite(str(image_path), image)

    output_dir = tmp_path / "assets"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "avatar_engine",
            "enroll",
            "--image",
            str(image_path),
            "--backend",
            "mock",
            "--output-dir",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "avatar generato" in result.stdout
    assert output_dir.exists()
    assert any(output_dir.iterdir())
