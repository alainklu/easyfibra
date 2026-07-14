from modules.avatar.protocol import ExpressionState, GazeState, AvatarMessage


def test_expression_smoothing():
    a = ExpressionState(jaw_open=0.0, smile=0.0)
    b = ExpressionState(jaw_open=1.0, smile=1.0)
    m = a.smoothed_toward(b, 0.5)
    assert abs(m.jaw_open - 0.5) < 1e-6
    assert abs(m.smile - 0.5) < 1e-6


def test_gaze_smoothing():
    a = GazeState(yaw=-1.0, pitch=0.0)
    b = GazeState(yaw=1.0, pitch=0.5)
    m = a.smoothed_toward(b, 0.25)
    assert abs(m.yaw - (-0.5)) < 1e-6


def test_message_roundtrip():
    msg = AvatarMessage(command="ping", payload={"x": 1})
    restored = AvatarMessage.from_dict(msg.to_dict())
    assert restored.command == "ping"
    assert restored.payload["x"] == 1
