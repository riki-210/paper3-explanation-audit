import os, sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

MEAN = np.array((0.485, 0.456, 0.406), np.float32).reshape(3, 1, 1)
STD = np.array((0.229, 0.224, 0.225), np.float32).reshape(3, 1, 1)


def _prep():
    repo = os.environ.get("MURA_REPO", os.path.expanduser("~/mura-fm-eval"))
    sys.path.insert(0, os.path.join(repo, "training"))
    from preprocessing_v2 import load_and_preprocess_v2
    return load_and_preprocess_v2


def load_one(path, img_size):
    """Identical to Paper 2: autocrop + CLAHE, then ImageNet normalisation. Returns float32 CxHxW."""
    img = _prep()(path, img_size, use_autocrop=True, use_clahe=True)
    x = np.ascontiguousarray(np.transpose(img, (2, 0, 1)), dtype=np.float32)
    return (x - MEAN) / STD


def load_split(index_csv, region, split, data_root=None, limit=0):
    df = pd.read_csv(index_csv)
    df = df[(df["region"] == region) & (df["split"] == split)].reset_index(drop=True)
    if data_root:
        df["image_path"] = df["image_path"].map(lambda p: p if os.path.isabs(p) else os.path.join(data_root, p))
    return df.head(limit) if limit else df


def stratified_sample(df, n, seed=0):
    """n images, balanced over fracture_label, deterministic."""
    parts = [g.sample(min(len(g), n // 2), random_state=seed) for _, g in df.groupby("fracture_label")]
    return pd.concat(parts).sort_index().reset_index(drop=True)


class XrDS(Dataset):
    def __init__(self, df, img_size, augment=False, marker=None):
        """marker: optional callable (x, label, idx) -> x applied after normalisation (planted-shortcut benchmark)."""
        self.p, self.y, self.s, self.aug, self.marker = df["image_path"].values, df["fracture_label"].values.astype(np.int64), img_size, augment, marker

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        x = load_one(self.p[i], self.s)
        if self.aug:
            if np.random.rand() < 0.5: x = x[:, :, ::-1]
            if np.random.rand() < 0.5: x = x[:, ::-1, :]
            x = np.ascontiguousarray(x)
        if self.marker is not None:
            x = self.marker(x, int(self.y[i]), i)
        return torch.from_numpy(x), int(self.y[i])
