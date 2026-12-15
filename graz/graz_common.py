"""GRAZPEDWRI-DX helpers: split + labels + fracture boxes. Image-level label = dataset.csv fracture_visible == 1."""
import os, numpy as np, pandas as pd
from PIL import Image

MEAN = np.array((0.485, 0.456, 0.406), np.float32).reshape(3, 1, 1)
STD = np.array((0.229, 0.224, 0.225), np.float32).reshape(3, 1, 1)
FRACTURE_CLASS = 3


def _pick(cols, cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in low: return low[c]
    return None


def load_table(root, index_csv, split):
    meta = pd.read_csv(os.path.join(root, "dataset.csv"))
    idx = pd.read_csv(index_csv)
    print("dataset.csv columns:", list(meta.columns)); print("graz_index.csv columns:", list(idx.columns), flush=True)
    stem_m = _pick(meta.columns, ["filestem", "stem", "filename"])
    stem_i = _pick(idx.columns, ["filestem", "stem", "image_id", "filename", "image", "path", "image_path"])
    spl = _pick(idx.columns, ["split", "subset", "set"])
    assert stem_m and stem_i and spl, f"cannot find stem/split columns: {stem_m} {stem_i} {spl}"
    idx = idx.copy()
    idx["stem"] = idx[stem_i].astype(str).map(lambda s: os.path.splitext(os.path.basename(s))[0])
    idx = idx[idx[spl].astype(str).str.lower().isin(["val", "valid", "validation"] if split == "validation" else [split])]
    meta = meta.copy(); meta["stem"] = meta[stem_m].astype(str).map(lambda s: os.path.splitext(os.path.basename(s))[0])
    df = idx[["stem"]].merge(meta[["stem", "fracture_visible"]], on="stem", how="left")
    df["label"] = (df["fracture_visible"].fillna(0).astype(float) == 1.0).astype(int)
    df["patient"] = df["stem"].str.split("_").str[0]
    df["path"] = df["stem"].map(lambda s: os.path.join(root, s + ".png"))
    return df.drop_duplicates("stem").reset_index(drop=True)


def read_boxes(root, stem):
    """YOLO fracture boxes -> list of (cx, cy, w, h) normalised."""
    p = os.path.join(root, "yolov5", "labels", stem + ".txt")
    out = []
    if os.path.exists(p):
        for ln in open(p):
            t = ln.split()
            if len(t) >= 5 and int(float(t[0])) == FRACTURE_CLASS:
                out.append(tuple(map(float, t[1:5])))
    return out


def box_mask(boxes, size):
    m = np.zeros((size, size), bool)
    for cx, cy, w, h in boxes:
        c0, c1 = int(np.floor((cx - w / 2) * size)), int(np.ceil((cx + w / 2) * size))
        r0, r1 = int(np.floor((cy - h / 2) * size)), int(np.ceil((cy + h / 2) * size))
        m[max(r0, 0):min(r1, size), max(c0, 0):min(c1, size)] = True
    return m


def load_img(path, size=224):
    """Plain resize to size x size (no autocrop, so normalised box coordinates stay valid).
    GRAZ PNGs are 16-bit (mode I;16): read the raw array, stretch the 0.5-99.5 percentile range to [0,1] (robust to saturated pixels),
    then resize as float. (An earlier version used PIL convert('L'), which saturates 16-bit data to white.)"""
    a = np.asarray(Image.open(path))
    if a.ndim == 3: a = a[..., 0]
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [0.5, 99.5])
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    a = np.asarray(Image.fromarray(a).resize((size, size), Image.BILINEAR), np.float32)
    x = np.repeat(a[None], 3, 0)
    return (x - MEAN) / STD
