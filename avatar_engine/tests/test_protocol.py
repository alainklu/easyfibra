import pytest

from avatar_engine.transport.protocol import (
    AvatarStateMessage,
    BiometricIdentityMessage,
    ControlCommand,
    EventMessage,
    ProtocolError,
    TtsAudioChunkMessage,
    decode_message,
    encode_message,
)


def test_avatar_state_message_roundtrip():
    msg = AvatarStateMessage(
        seq=1,
        timestamp=123.456,
        avatar_id="abc123",
        head_yaw_deg=12.5,
        gaze_x=0.3,
        mouth_open=0.7,
        blendshapes={"happy": 0.8, "neutral": 0.2},
    )
    frames = encode_message(msg, "avatar/state")
    assert frames[0] == b"avatar/state"

    topic, decoded = decode_message(frames, AvatarStateMessage)
    assert topic == "avatar/state"
    assert decoded == msg


def test_control_command_validates_command_name():
    ControlCommand(command="speak_start")  # valido, non deve lanciare
    with pytest.raises(ProtocolError):
        ControlCommand(command="not_a_real_command")


def test_control_command_roundtrip_with_params():
    cmd = ControlCommand(command="set_expression", params={"name": "happy", "weight": 0.9})
    frames = encode_message(cmd, "avatar/control")
    topic, decoded = decode_message(frames, ControlCommand)
    assert topic == "avatar/control"
    assert decoded.command == "set_expression"
    assert decoded.params == {"name": "happy", "weight": 0.9}


def test_event_message_roundtrip():
    evt = EventMessage(event="avatar_loaded", data={"avatar_id": "xyz"}, level="info")
    frames = encode_message(evt, "avatar/events")
    _topic, decoded = decode_message(frames, EventMessage)
    assert decoded.event == "avatar_loaded"
    assert decoded.data == {"avatar_id": "xyz"}


def test_tts_audio_chunk_message_roundtrip():
    msg = TtsAudioChunkMessage(seq=1, timestamp=1.0, sample_rate=16000, pcm_base64="AAAA", is_final=True)
    frames = encode_message(msg, "tts/audio")
    _topic, decoded = decode_message(frames, TtsAudioChunkMessage)
    assert decoded.sample_rate == 16000
    assert decoded.is_final is True


def test_biometric_identity_message_roundtrip():
    msg = BiometricIdentityMessage(
        timestamp=1.0, person_id="p1", confidence=0.95, is_known=True, track_x=0.1, track_y=-0.2
    )
    frames = encode_message(msg, "biometric/identity")
    _topic, decoded = decode_message(frames, BiometricIdentityMessage)
    assert decoded.person_id == "p1"
    assert decoded.track_x == 0.1


def test_decode_message_wrong_frame_count_raises():
    with pytest.raises(ProtocolError):
        decode_message([b"only_one_frame"], AvatarStateMessage)


def test_from_bytes_invalid_json_raises():
    with pytest.raises(ProtocolError):
        AvatarStateMessage.from_bytes(b"not json")
