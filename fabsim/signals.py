"""Fab layout and the synthetic sensor-signal model (pure, seeded, no I/O).

Signal per sample = nominal + chamber offset + wafer offset + AR(1) noise + active fault effects.
Twin-chamber tools run odd slots in chamber A and even slots in chamber B, so the per-tool SPC chart
sees alternating chamber offsets, like a real dual-chamber platform.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Channel:
    name: str
    nominal: float
    sd: float
    unit: str


TOOL_TYPES: dict[str, list[Channel]] = {
    "CVD": [
        Channel("pressure", 2.0, 0.02, "Torr"),
        Channel("temperature", 400.0, 1.0, "C"),
        Channel("gas_flow", 500.0, 4.0, "sccm"),
        Channel("rf_power", 300.0, 2.0, "W"),
        Channel("thickness", 1000.0, 8.0, "A"),
    ],
    "ETCH": [
        Channel("pressure", 50.0, 0.5, "mTorr"),
        Channel("rf_power", 800.0, 5.0, "W"),
        Channel("temperature", 60.0, 0.5, "C"),
        Channel("gas_flow", 100.0, 1.0, "sccm"),
        Channel("dc_bias", 350.0, 3.0, "V"),
    ],
    "CMP": [
        Channel("down_force", 3.0, 0.03, "psi"),
        Channel("platen_rpm", 90.0, 0.5, "rpm"),
        Channel("slurry_flow", 200.0, 2.0, "ml/min"),
        Channel("temperature", 45.0, 0.4, "C"),
        Channel("removal_rate", 2500.0, 20.0, "A/min"),
    ],
}

# tool_id -> (type, HSMS port)
TOOLS: dict[str, tuple[str, int]] = {
    "CVD-01": ("CVD", 5001),
    "ETCH-01": ("ETCH", 5002),
    "ETCH-02": ("ETCH", 5003),
    "CMP-01": ("CMP", 5004),
}
ROUTE = ["CVD", "ETCH", "CMP"]
RECIPES = {"CVD": "CVD_OX_1K", "ETCH": "ETCH_POLY_A", "CMP": "CMP_OX_STD"}
CHAMBERS = ("A", "B")

CHAMBER_OFFSET_SD = 3.0
WAFER_OFFSET_SD = 0.3
AR_PHI = 0.5

FAULT_KINDS = ("step", "drift", "spike", "noise", "defect")
# FR-1.7: each fault kind maps to a WM-811K defect class (override per fault with defect_class)
DEFAULT_DEFECT = {"step": "Center", "drift": "Edge-Ring", "spike": "Scratch", "noise": "Random", "defect": "Loc"}
DEFAULT_MAGNITUDE = {"step": 10.0, "drift": 0.6, "spike": 8.0, "noise": 3.0, "defect": 0.0}


@dataclass
class Fault:
    tool_id: str
    kind: str
    channel: str | None = None
    magnitude: float | None = None  # step/spike: sd units; drift: sd per wafer; noise: sd multiplier
    defect_class: str | None = None
    start_ts: float = 0.0
    wafers: int = field(default=0)  # wafers processed since the fault became active

    def __post_init__(self) -> None:
        if self.kind not in FAULT_KINDS:
            raise ValueError(f"unknown fault kind {self.kind}")
        ttype = TOOLS[self.tool_id][0]
        names = [c.name for c in TOOL_TYPES[ttype]]
        if self.kind != "defect" and self.channel not in names:
            raise ValueError(f"{self.tool_id} has no channel {self.channel}; one of {names}")
        if self.magnitude is None:
            self.magnitude = DEFAULT_MAGNITUDE[self.kind]
        if self.defect_class is None:
            self.defect_class = DEFAULT_DEFECT[self.kind]


def chamber_for(slot: int) -> str:
    return CHAMBERS[(slot - 1) % len(CHAMBERS)]


def rng_for(seed: int, *parts: str | int) -> np.random.Generator:
    key = [seed] + [zlib.crc32(str(p).encode()) for p in parts]
    return np.random.default_rng(key)


def wafer_trace(
    tool_id: str, lot_id: str, slot: int, n: int, seed: int, faults: list[Fault] = ()
) -> dict[str, np.ndarray]:
    """Samples for one wafer step on one tool. Deterministic for (seed, tool, lot, slot, faults)."""
    ttype = TOOLS[tool_id][0]
    rng = rng_for(seed, tool_id, lot_id, slot)
    sign = -0.5 if chamber_for(slot) == "A" else 0.5
    out: dict[str, np.ndarray] = {}
    for ch in TOOL_TYPES[ttype]:
        sd = ch.sd
        for f in faults:
            if f.kind == "noise" and f.channel == ch.name:
                sd *= f.magnitude
        z = rng.standard_normal(n)
        e = np.empty(n)
        e[0] = z[0]
        for i in range(1, n):
            e[i] = AR_PHI * e[i - 1] + np.sqrt(1 - AR_PHI**2) * z[i]
        x = ch.nominal + ch.sd * (sign * CHAMBER_OFFSET_SD + WAFER_OFFSET_SD * rng.standard_normal()) + sd * e
        for f in faults:
            if f.channel != ch.name:
                continue
            if f.kind == "step":
                x = x + f.magnitude * ch.sd
            elif f.kind == "drift":
                x = x + f.magnitude * ch.sd * f.wafers
            elif f.kind == "spike":
                hit = rng.random(n) < 0.1
                hit[n // 2] = True  # at least one spike per wafer
                x = x + hit * f.magnitude * ch.sd
        out[ch.name] = x
    return out


def draw_map(pool: dict[str, list[int]], label: str, seed: int, *key: str | int) -> int | None:
    """Pick a WM-811K test-split map index of the given class (FR-1.7). None if no pool is loaded."""
    idx = pool.get(label) or pool.get("none")
    if not idx:
        return None
    return int(idx[rng_for(seed, "map", *key).integers(len(idx))])
