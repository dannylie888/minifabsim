"""Lot state machine (FR-3.1) and hold-release outcomes (FR-3.4). Pure: no I/O."""

from __future__ import annotations

from enum import StrEnum


class LotState(StrEnum):
    WAITING = "WAITING"
    PROCESSING = "PROCESSING"
    ON_HOLD = "ON_HOLD"
    COMPLETE = "COMPLETE"
    SCRAPPED = "SCRAPPED"


class Disposition(StrEnum):
    RELEASE = "RELEASE"
    REWORK = "REWORK"
    SCRAP = "SCRAP"


ALLOWED: dict[LotState, set[LotState]] = {
    LotState.WAITING: {LotState.PROCESSING, LotState.ON_HOLD, LotState.COMPLETE},
    LotState.PROCESSING: {LotState.WAITING, LotState.ON_HOLD},
    LotState.ON_HOLD: {LotState.WAITING, LotState.PROCESSING, LotState.SCRAPPED},
    LotState.COMPLETE: set(),
    LotState.SCRAPPED: set(),
}


class IllegalTransition(ValueError):
    pass


def check(cur: str, new: str) -> LotState:
    cur, new = LotState(cur), LotState(new)
    if new not in ALLOWED[cur]:
        raise IllegalTransition(f"{cur} -> {new}")
    return new


def after_step_end(state: str, current_step: int) -> tuple[LotState, int]:
    """A tool finished a step (LotEnd, not aborted). A held lot stays held; others wait for the next step.
    The last step also lands in WAITING: the dispatcher completes it after final inspection."""
    nxt = current_step + 1
    if LotState(state) == LotState.ON_HOLD:
        return LotState.ON_HOLD, nxt
    return check(state, LotState.WAITING), nxt


def after_release(disposition: str, current_step: int, step_in_progress: bool) -> tuple[LotState, int, str | None]:
    """State after the last open hold on a lot is closed. Returns (state, current_step, tool command)."""
    d = Disposition(disposition)
    if d == Disposition.SCRAP:
        return LotState.SCRAPPED, current_step, "ABORT" if step_in_progress else None
    if d == Disposition.REWORK:
        if step_in_progress:  # abort the running step and redo it
            return LotState.WAITING, current_step, "ABORT"
        return LotState.WAITING, max(current_step - 1, 0), None
    if step_in_progress:
        return LotState.PROCESSING, current_step, "RESUME"
    return LotState.WAITING, current_step, None
