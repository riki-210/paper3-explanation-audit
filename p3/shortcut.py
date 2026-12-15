"""Planted-shortcut benchmark: a small bright marker whose presence is correlated with the label.
Applied in *normalised tensor space after preprocessing* because autocrop removes image borders."""
import numpy as np

MARK_VALUE = 3.0   # bright in normalised units


def marker_box(H, W, size_frac=0.10, offset_frac=0.04):
    s, o = int(H * size_frac), int(H * offset_frac)
    return (o, o + s, o, o + s)   # r0, r1, c0, c1 (top-left)


def add_marker(x, box):
    """x: CxHxW array. Returns a copy with the marker painted."""
    y = x.copy()
    r0, r1, c0, c1 = box
    y[:, r0:r1, c0:c1] = MARK_VALUE
    return y


def has_marker(label, idx, rho, seed):
    """Marker is present iff label==1 with probability rho (agrees with label), else the opposite.
    rho=0.5 -> uninformative marker. Deterministic per (idx, seed)."""
    agree = np.random.RandomState(seed * 1_000_003 + idx).rand() < rho
    return bool(label == 1) if agree else bool(label == 0)


def condition_marker(label, condition):
    """Evaluation conditions: 'congruent' (marker iff y=1), 'flipped' (marker iff y=0), 'none', 'all'."""
    return {"congruent": label == 1, "flipped": label == 0, "none": False, "all": True}[condition]
