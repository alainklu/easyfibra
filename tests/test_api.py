from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from avatar_orchestrator.api import create_app


def make_portrait() -> bytes:
    image = Image.new("RGB", (300, 300), "purple")
    payload = BytesIO()
    image.save(payload, "JPEG")
    return payload.getvalue()


def test_photo_creates_session_and_control_streams(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/v1/avatars/from-photo",
        data={"consent": "true"},
        files={"image": ("portrait.jpg", make_portrait(), "image/jpeg")},
    )

    assert response.status_code == 201
    session = response.json()
    assert session["avatar_asset_url"].startswith("/assets/")

    updated = client.put(
        f"/v1/sessions/{session['session_id']}/control",
        json={"expression": "happy", "expression_intensity": 0.7, "gaze": {"x": 0.1, "y": -0.2}},
    )
    assert updated.status_code == 200
    assert updated.json()["control"]["expression"] == "happy"

    deleted = client.delete(f"/v1/sessions/{session['session_id']}")
    assert deleted.status_code == 204
    assert not list(tmp_path.glob("*.webp"))


def test_photo_requires_explicit_consent(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/v1/avatars/from-photo",
        data={"consent": "false"},
        files={"image": ("portrait.jpg", make_portrait(), "image/jpeg")},
    )

    assert response.status_code == 422
