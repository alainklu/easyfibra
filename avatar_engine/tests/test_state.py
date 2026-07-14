from avatar_engine.animation.state import STANDARD_EXPRESSIONS, AvatarState


def test_default_state_has_all_standard_expressions_at_zero():
    state = AvatarState()
    for name in STANDARD_EXPRESSIONS:
        assert state.blendshapes[name] == 0.0


def test_set_head_pose_clamps_to_limits():
    state = AvatarState()
    state.set_head_pose(100.0, 100.0, 100.0, max_yaw=45.0, max_pitch=25.0, max_roll=15.0)
    assert state.head_yaw_deg == 45.0
    assert state.head_pitch_deg == 25.0
    assert state.head_roll_deg == 15.0

    state.set_head_pose(-100.0, -100.0, -100.0, max_yaw=45.0, max_pitch=25.0, max_roll=15.0)
    assert state.head_yaw_deg == -45.0
    assert state.head_pitch_deg == -25.0
    assert state.head_roll_deg == -15.0


def test_set_gaze_clamps_to_unit_range():
    state = AvatarState()
    state.set_gaze(2.0, -2.0)
    assert state.gaze_x == 1.0
    assert state.gaze_y == -1.0


def test_set_mouth_open_clamps_to_zero_one():
    state = AvatarState()
    state.set_mouth_open(-0.5)
    assert state.mouth_open == 0.0
    state.set_mouth_open(1.5)
    assert state.mouth_open == 1.0


def test_set_expression_exclusive_zeroes_others():
    state = AvatarState()
    state.set_expression("happy", 1.0)
    state.set_expression("sad", 0.5)
    assert state.blendshapes["happy"] == 1.0
    assert state.blendshapes["sad"] == 0.5

    state.set_expression_exclusive("surprised", 0.9)
    assert state.blendshapes["surprised"] == 0.9
    assert state.blendshapes["happy"] == 0.0
    assert state.blendshapes["sad"] == 0.0


def test_set_expression_creates_custom_keys():
    state = AvatarState()
    state.set_expression("wink_left", 0.7)
    assert state.blendshapes["wink_left"] == 0.7


def test_reset_pose_zeroes_head_and_gaze():
    state = AvatarState()
    state.set_head_pose(20.0, 10.0, 5.0)
    state.set_gaze(0.5, -0.5)
    state.reset_pose()
    assert state.head_yaw_deg == 0.0
    assert state.head_pitch_deg == 0.0
    assert state.head_roll_deg == 0.0
    assert state.gaze_x == 0.0
    assert state.gaze_y == 0.0


def test_to_message_increments_sequence_and_copies_blendshapes():
    state = AvatarState(avatar_id="a1")
    state.set_mouth_open(0.3)
    msg1 = state.to_message(timestamp=1.0)
    msg2 = state.to_message(timestamp=2.0)
    assert msg1.avatar_id == "a1"
    assert msg1.mouth_open == 0.3
    assert msg2.seq == msg1.seq + 1
    # il dict di blendshape nel messaggio deve essere una copia indipendente
    msg1.blendshapes["happy"] = 999.0
    assert state.blendshapes["happy"] != 999.0
