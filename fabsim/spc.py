"""SPC math (pure): wafer summaries, baseline limits, Western Electric rules 1-4 and EWMA."""

from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass, field

import numpy as np

EWMA_LAMBDA = 0.2
EWMA_L = 3.0
BASELINE_WAFERS = int(os.getenv("BASELINE_WAFERS", "25"))

# FR-4.6 rule -> action table: log | hold | hold_pause. Override with SPC_ACTIONS='{"WE4": "log"}'.
ACTIONS = {"WE1": "hold_pause", "WE2": "hold_pause", "WE3": "hold_pause", "WE4": "hold", "EWMA": "hold_pause"}
ACTIONS.update(json.loads(os.getenv("SPC_ACTIONS", "{}")))
SEVERITY = {"hold_pause": "CRITICAL", "hold": "MAJOR", "log": "MINOR"}


def summarize(values: np.ndarray, dt: float = 1.0) -> dict[str, float]:
    """FR-4.1 wafer-level summary of one parameter's trace in one step."""
    v = np.asarray(values, dtype=float)
    slope = float(np.polyfit(np.arange(len(v)) * dt, v, 1)[0]) if len(v) > 1 else 0.0
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "max": float(v.max()), "slope": slope}


@dataclass
class Limits:
    center: float
    sigma: float

    @property
    def ucl(self) -> float:
        return self.center + 3 * self.sigma

    @property
    def lcl(self) -> float:
        return self.center - 3 * self.sigma

    @classmethod
    def from_baseline(cls, xs: list[float]) -> Limits:
        a = np.asarray(xs, dtype=float)
        return cls(float(a.mean()), float(a.std(ddof=1)) or 1e-9)


def we_rules(z: list[float]) -> list[str]:
    """Western Electric rules that fire on the newest point. z = standardized points, oldest first."""
    fired = []
    last = z[-1]
    side = 1 if last > 0 else -1
    if abs(last) > 3:
        fired.append("WE1")
    w3 = z[-3:]
    if len(w3) == 3 and abs(last) > 2 and sum(1 for x in w3 if x * side > 2) >= 2:
        fired.append("WE2")
    w5 = z[-5:]
    if len(w5) == 5 and abs(last) > 1 and sum(1 for x in w5 if x * side > 1) >= 4:
        fired.append("WE3")
    w8 = z[-8:]
    if len(w8) == 8 and all(x * side > 0 for x in w8):
        fired.append("WE4")
    return fired


@dataclass
class Chart:
    """X-bar chart of a wafer-level statistic with WE rules and an EWMA companion chart."""

    limits: Limits
    window: deque = field(default_factory=lambda: deque(maxlen=8))
    ewma: float | None = None
    n: int = 0

    def add(self, x: float) -> list[str]:
        lim = self.limits
        self.window.append((x - lim.center) / lim.sigma)
        self.n += 1
        prev = lim.center if self.ewma is None else self.ewma
        self.ewma = EWMA_LAMBDA * x + (1 - EWMA_LAMBDA) * prev
        width = EWMA_L * lim.sigma * np.sqrt(
            EWMA_LAMBDA / (2 - EWMA_LAMBDA) * (1 - (1 - EWMA_LAMBDA) ** (2 * self.n))
        )
        fired = we_rules(list(self.window))
        if abs(self.ewma - lim.center) > width:
            fired.append("EWMA")
        if fired:  # standard practice: restart run-rule counting and EWMA after a signal
            self.window.clear()
            self.ewma = None
            self.n = 0
        return fired


def worst_action(rules: list[str]) -> str:
    order = ["log", "hold", "hold_pause"]
    return max((ACTIONS.get(r, "log") for r in rules), key=order.index, default="log")
