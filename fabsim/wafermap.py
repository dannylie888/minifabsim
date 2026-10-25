"""WM-811K dataset prep (FR-5.1) and the wafer-map CNN shared by training and inference.

    python -m fabsim.wafermap LSWMD.pkl     # -> data/wm811k_64.npz, data/test_split.npz
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

LABELS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "none"]
DEFECTS = LABELS[:-1]
SIZE = 64
SPLIT_SEED = 42


def load_lswmd(path: str):
    """LSWMD.pkl is a Python-2 / pandas-0.x pickle: needs latin-1 strings and renamed index classes."""
    import pandas as pd

    class Compat(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            module = module.replace("pandas.indexes", "pandas.core.indexes")
            if name in ("Int64Index", "Float64Index"):
                return pd.Index
            return super().find_class(module, name)

    with open(path, "rb") as f:
        return Compat(f, encoding="latin1").load()


def resize(m: np.ndarray, size: int = SIZE) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.fromarray(m.astype(np.uint8)).resize((size, size), Image.NEAREST))


def to_input(maps: np.ndarray) -> np.ndarray:
    """uint8 maps (0 off-wafer, 1 good die, 2 bad die) -> float32 [N, 2, H, W] (wafer mask, defect mask)."""
    return np.stack([maps >= 1, maps == 2], axis=1).astype(np.float32)


def prepare(pkl: str, out_dir: str = "data") -> None:
    df = load_lswmd(pkl)
    lab = df["failureType"].map(lambda v: str(np.asarray(v).ravel()[0]) if np.asarray(v).size else "")
    keep = lab.isin(LABELS).to_numpy()
    src = np.flatnonzero(keep)
    y = np.array([LABELS.index(s) for s in lab[keep]], dtype=np.int64)
    X = np.stack([resize(m) for m in df["waferMap"].to_numpy()[keep]])
    # fixed stratified 70/15/15 split
    rng = np.random.default_rng(SPLIT_SEED)
    split = np.zeros(len(y), dtype=np.int8)
    for k in range(len(LABELS)):
        idx = rng.permutation(np.flatnonzero(y == k))
        n_tr, n_va = int(0.7 * len(idx)), int(0.15 * len(idx))
        split[idx[n_tr:n_tr + n_va]] = 1
        split[idx[n_tr + n_va:]] = 2
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    names = np.array(LABELS)
    np.savez_compressed(out / "wm811k_64.npz", X=X, y=y, split=split, src=src, label_names=names)
    t = split == 2
    np.savez_compressed(out / "test_split.npz", X=X[t], y=y[t], src=src[t], label_names=names)
    print({LABELS[k]: int((y == k).sum()) for k in range(len(LABELS))}, "test:", int(t.sum()))


class MapStore:
    """Wafer maps of the WM-811K test split, addressed by their LSWMD.pkl row index."""

    def __init__(self, path: Path) -> None:
        d = np.load(path)
        self.X, self.y = d["X"], d["y"]
        self.row = {int(s): i for i, s in enumerate(d["src"])}

    def get(self, src: int) -> np.ndarray:
        return self.X[self.row[src]]


def build_model():
    import torch.nn as nn

    def block(i: int, o: int) -> nn.Sequential:  # one conv per block keeps an epoch ~2 min on a laptop CPU
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(block(2, 32), block(32, 64), block(64, 128), block(128, 128),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, len(LABELS)))


if __name__ == "__main__":
    prepare(sys.argv[1] if len(sys.argv) > 1 else "LSWMD.pkl")
