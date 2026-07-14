import json

import pytest

from avatar_module.comm import protocol


def test_command_roundtrip():
    raw = protocol.Command(cmd="set_expression", args={"name": "happy"}).to_bytes()
    command = protocol.parse_command(raw)
    assert command.cmd == "set_expression"
    assert command.args == {"name": "happy"}


def test_parse_rejects_malformed_json():
    with pytest.raises(ValueError):
        protocol.parse_command(b"non-json")


def test_parse_rejects_unknown_command():
    with pytest.raises(ValueError, match="sconosciuto"):
        protocol.parse_command(json.dumps({"cmd": "esplodi"}).encode())


def test_parse_rejects_missing_cmd():
    with pytest.raises(ValueError, match="cmd"):
        protocol.parse_command(b"{}")


def test_event_multipart_topic():
    parts = protocol.Event(event="person_detected", data={"x": 1}).to_multipart()
    assert parts[0] == b"person_detected"
    payload = json.loads(parts[1])
    assert payload["event"] == "person_detected"
    assert payload["x"] == 1


def test_audio_frame_roundtrip():
    frame = protocol.make_audio_frame(b"\x00\x01", 22050, dtype="int16", final=True)
    header, payload = protocol.parse_audio_frame(frame)
    assert header["sample_rate"] == 22050
    assert header["final"] is True
    assert payload == b"\x00\x01"


def test_audio_frame_wrong_parts():
    with pytest.raises(ValueError):
        protocol.parse_audio_frame([b"solo-una-parte"])
