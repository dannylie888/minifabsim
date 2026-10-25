"""FR-5.1/5.2: train the wafer-map CNN on CPU, report macro-F1 / per-class recall / confusion matrix.

    python -m fabsim.train      # needs data/wm811k_64.npz (python -m fabsim.wafermap LSWMD.pkl)
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import DATA_DIR, MODEL_DIR
from .wafermap import DEFECTS, LABELS, build_model, to_input

EPOCHS = int(os.getenv("EPOCHS", "12"))
NONE_PER_EPOCH = int(os.getenv("NONE_PER_EPOCH", "20000"))
MAX_NONE_FP = 0.001  # pick the lowest hold threshold whose false-hold rate on healthy (val) maps is <= 0.1 %


def confusion(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    cm = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    np.add.at(cm, (y, p), 1)
    return cm


def scores(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    recall = tp / np.maximum(cm.sum(1), 1)
    precision = tp / np.maximum(cm.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    k = len(DEFECTS)  # macro over the 8 defect classes ("none" excluded)
    return {"macro_f1_defects": float(f1[:k].mean()), "accuracy": float(tp.sum() / cm.sum()),
            "per_class": {LABELS[i]: {"recall": round(float(recall[i]), 4), "precision": round(float(precision[i]), 4),
                                      "f1": round(float(f1[i]), 4), "n": int(cm[i].sum())} for i in range(len(LABELS))}}


@torch.no_grad()
def predict(model, X: np.ndarray, bs: int = 1024) -> np.ndarray:
    model.eval()
    out = [F.softmax(model(torch.from_numpy(to_input(X[i:i + bs]))), 1).numpy() for i in range(0, len(X), bs)]
    return np.concatenate(out)


def augment(xb: torch.Tensor) -> torch.Tensor:
    xb = torch.rot90(xb, int(torch.randint(4, ())), (2, 3))  # wafer maps have no preferred orientation
    flip = torch.rand(len(xb)) < 0.5
    xb[flip] = torch.flip(xb[flip], (3,))
    return xb


def main() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(os.cpu_count() or 4)
    rng = np.random.default_rng(0)
    d = np.load(Path(DATA_DIR) / "wm811k_64.npz")
    X, y, split = d["X"], d["y"], d["split"]
    tr, va, te = (np.flatnonzero(split == s) for s in (0, 1, 2))
    tr_def, tr_none = tr[y[tr] != LABELS.index("none")], tr[y[tr] == LABELS.index("none")]

    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = EPOCHS * ((len(tr_def) + NONE_PER_EPOCH) // 256 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    best, best_state = -1.0, None
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        idx = np.concatenate([tr_def, rng.choice(tr_none, NONE_PER_EPOCH, replace=False)])
        rng.shuffle(idx)
        counts = np.bincount(y[idx], minlength=len(LABELS)).astype(float)
        w = torch.tensor((counts.max() / np.maximum(counts, 1)) ** 0.5, dtype=torch.float32)  # weighted loss
        for i in range(0, len(idx), 256):
            b = idx[i:i + 256]
            xb, yb = augment(torch.from_numpy(to_input(X[b]))), torch.from_numpy(y[b])
            loss = F.cross_entropy(model(xb), yb, weight=w, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        f1 = scores(confusion(y[va], predict(model, X[va]).argmax(1)))["macro_f1_defects"]
        print(f"epoch {ep + 1}/{EPOCHS} loss {loss.item():.3f} val macro-F1 {f1:.4f} ({time.time() - t0:.0f}s)",
              flush=True)
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    # hold threshold from validation: lowest confidence whose false-hold rate on "none" maps <= MAX_NONE_FP
    pv = predict(model, X[va])
    none_v = y[va] == LABELS.index("none")
    conf_def = np.where(pv.argmax(1) != LABELS.index("none"), pv.max(1), 0.0)
    threshold = next((t for t in np.arange(0.5, 1.0, 0.01) if (conf_def[none_v] >= t).mean() <= MAX_NONE_FP), 0.99)

    pt = predict(model, X[te])
    cm = confusion(y[te], pt.argmax(1))
    m = scores(cm)
    none_t = y[te] == LABELS.index("none")
    conf_t = np.where(pt.argmax(1) != LABELS.index("none"), pt.max(1), 0.0)
    m.update(threshold=round(float(threshold), 2),
             test_false_hold_rate_none=float((conf_t[none_t] >= threshold).mean()),
             test_defect_hold_rate=float((conf_t[~none_t] >= threshold).mean()),
             confusion_matrix=cm.tolist(), labels=LABELS, n_test=int(len(te)),
             train_seconds=round(time.time() - t0), val_macro_f1_defects=best)

    buf = io.BytesIO()
    torch.save(best_state, buf)
    version = f"cnn-{datetime.now(UTC):%Y%m%d}-{hashlib.sha256(buf.getvalue()).hexdigest()[:8]}"
    m["model_version"] = version
    out = Path(MODEL_DIR)
    out.mkdir(exist_ok=True)
    torch.save({"state_dict": best_state, "version": version, "labels": LABELS, "threshold": m["threshold"]},
               out / "wafermap_cnn.pt")
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    plot_confusion(cm, out / "confusion_matrix.png", m["macro_f1_defects"])
    print(json.dumps({k: m[k] for k in ("model_version", "macro_f1_defects", "accuracy", "threshold",
                                         "test_false_hold_rate_none", "test_defect_hold_rate")}, indent=2))


def plot_confusion(cm: np.ndarray, path: Path, f1: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=45, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"WM-811K test split - macro-F1 (8 defect classes) = {f1:.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


if __name__ == "__main__":
    main()
