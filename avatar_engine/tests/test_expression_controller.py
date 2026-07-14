import pytest

from avatar_engine.animation.expression_controller import ExpressionController


def test_initial_state_is_neutral():
    controller = ExpressionController()
    weights = controller.update(timestamp=0.0)
    assert weights["neutral"] == 1.0
    assert weights["happy"] == 0.0


def test_set_expression_transitions_smoothly_over_duration():
    controller = ExpressionController()
    controller.set_expression("happy", 1.0, duration=1.0, timestamp=0.0)

    mid = controller.update(timestamp=0.5)
    assert 0.0 < mid["happy"] < 1.0
    assert 0.0 < mid["neutral"] < 1.0  # sta scendendo verso 0 in parallelo

    end = controller.update(timestamp=1.0)
    assert end["happy"] == pytest.approx(1.0, abs=1e-6)
    assert end["neutral"] == pytest.approx(0.0, abs=1e-6)


def test_set_expression_exclusive_zeroes_other_expressions():
    controller = ExpressionController()
    controller.set_expression("sad", 1.0, duration=0.1, timestamp=0.0)
    controller.update(timestamp=0.1)

    controller.set_expression("happy", 1.0, exclusive=True, duration=0.1, timestamp=0.1)
    result = controller.update(timestamp=0.2)
    assert result["happy"] == pytest.approx(1.0, abs=1e-6)
    assert result["sad"] == pytest.approx(0.0, abs=1e-6)


def test_set_expression_non_exclusive_preserves_other_expressions():
    controller = ExpressionController()
    controller.set_expression("neutral", 0.0, duration=0.0, timestamp=0.0)
    controller.set_expression("happy", 0.5, exclusive=False, duration=0.0, timestamp=0.0)
    controller.set_expression("surprised", 0.3, exclusive=False, duration=0.0, timestamp=0.0)
    result = controller.update(timestamp=0.01)
    assert result["happy"] == pytest.approx(0.5, abs=1e-2)
    assert result["surprised"] == pytest.approx(0.3, abs=1e-2)


def test_weight_is_clamped_to_zero_one():
    controller = ExpressionController()
    controller.set_expression("happy", 5.0, duration=0.0, timestamp=0.0)
    result = controller.update(timestamp=0.01)
    assert result["happy"] == pytest.approx(1.0, abs=1e-6)


def test_custom_expression_name_is_supported():
    controller = ExpressionController()
    controller.set_expression("wink_left", 1.0, exclusive=False, duration=0.0, timestamp=0.0)
    result = controller.update(timestamp=0.01)
    assert result["wink_left"] == pytest.approx(1.0, abs=1e-6)
