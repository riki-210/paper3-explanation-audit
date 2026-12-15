"""Pure-numpy explanation metrics. `predict_fn(x[N,C,H,W] float32) -> probs[N,2]` is the only model interface,
so everything here is testable without torch."""
import numpy as np
from scipy.stats import rankdata, spearmanr


def cell_scores(attr, g):
    """Mean attribution per cell of a g x g grid. attr: HxW."""
    H, W = attr.shape
    rows, cols = np.array_split(np.arange(H), g), np.array_split(np.arange(W), g)
    return np.array([[attr[np.ix_(r, c)].mean() for c in cols] for r in rows])


def upsample_cells(cell_mask, H, W):
    g = cell_mask.shape[0]
    ri, ci = (np.arange(H) * g) // H, (np.arange(W) * g) // W
    return cell_mask[np.ix_(ri, ci)]


def top_mask(attr, g, frac, descending=True):
    """Boolean HxW mask covering the top `frac` of grid cells ranked by attribution."""
    s = cell_scores(attr, g).ravel()
    k = int(round(frac * s.size))
    order = np.argsort(-s if descending else s, kind="stable")
    m = np.zeros(s.size, bool)
    m[order[:k]] = True
    return upsample_cells(m.reshape(g, g), *attr.shape)


def make_baseline(x, kind, seed=0):
    """x: CxHxW (already normalised). Three protocols so conclusions do not hinge on one choice."""
    if kind == "zero":      # dataset-mean grey in normalised space
        return np.zeros_like(x)
    if kind == "blur":
        from scipy.ndimage import gaussian_filter
        return np.stack([gaussian_filter(c, sigma=8) for c in x]).astype(x.dtype)
    if kind == "noise":
        rng = np.random.RandomState(seed)
        return rng.normal(0, 1, x.shape).astype(x.dtype)
    raise ValueError(kind)


def _probs(predict_fn, xs, target, bs=64):
    out = []
    for i in range(0, len(xs), bs):
        out.append(predict_fn(np.stack(xs[i:i + bs]))[:, target])
    return np.concatenate(out)


def curve(predict_fn, x, attr, target, baseline, g=16, steps=11, mode="deletion", order="attr", seed=0):
    """Deletion: replace top cells by baseline. Insertion: start from baseline, reveal top cells."""
    fr = np.linspace(0, 1, steps)
    if order == "random":
        attr = np.random.RandomState(seed).rand(*attr.shape)
    xs = []
    for f in fr:
        m = top_mask(attr, g, f)[None]
        xs.append(np.where(m, baseline, x) if mode == "deletion" else np.where(m, x, baseline))
    p = _probs(predict_fn, xs, target)
    return fr, p


def auc(fr, p):
    return float(np.sum((p[1:] + p[:-1]) / 2 * np.diff(fr)))


def faithfulness(predict_fn, x, attr, target, baseline_kind="blur", g=16, steps=11, seed=0):
    """Deletion/insertion AUC for the attribution and for a random-order control, plus the
    random-corrected scores (positive = better than chance), and sufficiency/comprehensiveness at 10/20%."""
    b = make_baseline(x, baseline_kind, seed)
    res = {}
    for mode in ("deletion", "insertion"):
        fr, p = curve(predict_fn, x, attr, target, b, g, steps, mode)
        rnd = np.mean([auc(*curve(predict_fn, x, attr, target, b, g, steps, mode, "random", seed + s))
                       for s in range(3)])
        res[mode + "_auc"] = auc(fr, p)
        res[mode + "_auc_random"] = float(rnd)
    res["deletion_gain"] = res["deletion_auc_random"] - res["deletion_auc"]      # lower AUC than random = good
    res["insertion_gain"] = res["insertion_auc"] - res["insertion_auc_random"]   # higher AUC than random = good
    p0 = float(predict_fn(x[None])[0, target])
    for f in (0.1, 0.2):
        m = top_mask(attr, g, f)[None]
        pc = float(predict_fn(np.where(m, b, x)[None])[0, target])   # remove top-f
        ps = float(predict_fn(np.where(m, x, b)[None])[0, target])   # keep only top-f
        res[f"comprehensiveness@{int(f*100)}"] = p0 - pc
        res[f"sufficiency@{int(f*100)}"] = p0 - ps                   # lower = more sufficient
    res["p0"] = p0
    return res


def rank_corr(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(spearmanr(a, b)[0])


def topk_iou(a, b, g=16, frac=0.2):
    ma, mb = top_mask(a, g, frac), top_mask(b, g, frac)
    u = (ma | mb).sum()
    return float((ma & mb).sum() / u) if u else 0.0


def mass_ratio(attr, box):
    """Share of positive attribution inside box=(r0,r1,c0,c1) divided by the box's area share.
    1 = no preference, >1 = explanation concentrates on the box."""
    a = np.clip(attr, 0, None)
    tot = a.sum()
    if tot == 0:
        return 0.0
    r0, r1, c0, c1 = box
    inside = a[r0:r1, c0:c1].sum() / tot
    area = (r1 - r0) * (c1 - c0) / attr.size
    return float(inside / area)


def border_mass(attr, frac=0.1):
    """Share of positive attribution in the outer frame of width frac*size (hardware/edge shortcut probe)."""
    a = np.clip(attr, 0, None)
    H, W = a.shape
    h, w = int(H * frac), int(W * frac)
    inner = a[h:H - h, w:W - w].sum()
    return float(1 - inner / a.sum()) if a.sum() > 0 else 0.0


def normalise_map(a):
    a = np.asarray(a, float)
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)
