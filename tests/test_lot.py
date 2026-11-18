import pytest

from fabsim.lot import IllegalTransition, LotState, after_release, after_step_end, check


def test_legal_transitions():
    assert check("WAITING", "PROCESSING") == LotState.PROCESSING
    assert check("PROCESSING", "ON_HOLD") == LotState.ON_HOLD
    assert check("WAITING", "ON_HOLD") == LotState.ON_HOLD
    assert check("ON_HOLD", "WAITING") == LotState.WAITING


@pytest.mark.parametrize("cur,new", [
    ("COMPLETE", "ON_HOLD"), ("COMPLETE", "WAITING"), ("SCRAPPED", "WAITING"),
    ("PROCESSING", "COMPLETE"), ("WAITING", "SCRAPPED"), ("ON_HOLD", "COMPLETE"),
])
def test_illegal_transitions_rejected(cur, new):
    with pytest.raises(IllegalTransition):
        check(cur, new)


def test_unknown_state_rejected():
    with pytest.raises(ValueError):
        check("WAITING", "SHIPPED")


def test_step_end_advances_and_keeps_hold():
    assert after_step_end("PROCESSING", 0) == (LotState.WAITING, 1)
    assert after_step_end("ON_HOLD", 1) == (LotState.ON_HOLD, 2)
    with pytest.raises(IllegalTransition):
        after_step_end("WAITING", 0)


def test_release_outcomes():
    assert after_release("RELEASE", 1, step_in_progress=True) == (LotState.PROCESSING, 1, "RESUME")
    assert after_release("RELEASE", 2, step_in_progress=False) == (LotState.WAITING, 2, None)
    assert after_release("REWORK", 2, step_in_progress=False) == (LotState.WAITING, 1, None)
    assert after_release("REWORK", 0, step_in_progress=False) == (LotState.WAITING, 0, None)
    assert after_release("REWORK", 1, step_in_progress=True) == (LotState.WAITING, 1, "ABORT")
    assert after_release("SCRAP", 1, step_in_progress=True) == (LotState.SCRAPPED, 1, "ABORT")
    assert after_release("SCRAP", 1, step_in_progress=False) == (LotState.SCRAPPED, 1, None)
    with pytest.raises(ValueError):
        after_release("SHIP", 0, False)
