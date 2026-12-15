"""MRI side of Paper 3: loads Paper 1's ResNet34 fold models (kept by run_baseline.py --keep-final-weights) and
reproduces Paper 1's input pipeline. Table/triplet code is numpy/pandas only (testable without torch)."""
import json, os, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

CLASS_NAMES = ["CN", "EMCI", "LMCI"]
IMG_SIZE = (208, 176)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
_ALIASES = {"CN": "CN", "NORMAL": "CN", "CONTROL": "CN", "EMCI": "EMCI", "E-MCI": "EMCI", "EARLYMCI": "EMCI",
            "EARLY_MCI": "EMCI", "LMCI": "LMCI", "L-MCI": "LMCI", "LATEMCI": "LMCI", "LATE_MCI": "LMCI"}


def informative_range(volume, threshold_frac=0.05):          # identical to run_baseline.py
    m = volume.reshape(volume.shape[0], -1).mean(axis=1)
    idx = np.where(m > m.max() * threshold_frac)[0]
    return (0, volume.shape[0] - 1) if len(idx) == 0 else (int(idx.min()), int(idx.max()))


def center_triplet_indices(start, end):
    """Paper 1 training/eval sampled these three positions with +-2 slice jitter. Explanations use the unjittered view."""
    span = end - start
    return [start + int(round(span * p)) for p in (0.25, 0.50, 0.75)]


def load_triplet(npy_path):
    """Returns 3xHxW float32 in [0,1] (NOT yet ImageNet-normalised)."""
    v = np.load(npy_path).astype(np.float32)
    s, e = informative_range(v)
    return np.stack([v[i] for i in center_triplet_indices(s, e)], 0)


def normalise(x):
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def build_table(project_root, processed_root):
    """Image master with Local_NPY_Path and integer Label, as built in run_baseline.py."""
    idx = defaultdict(list)
    for p in Path(processed_root).rglob("*.npy"):
        idx[p.name].append(p)
    df = pd.read_csv(os.path.join(project_root, "results", "adni_image_master_CN_EMCI_LMCI.csv"))
    df["ImageID_Tag"] = "I" + df["ImageID"].astype(str).str.replace("I", "", regex=False).str.strip()
    df["Local_NPY_Path"] = df["ImageID_Tag"].map(lambda t: str(idx[f"{t}.npy"][0]) if idx.get(f"{t}.npy") else None)
    df = df[df["Local_NPY_Path"].notna()].copy()
    key = lambda v: _ALIASES[re.sub(r"\s+", "", str(v)).upper()]
    df["Label"] = df["Research_Group"].map(lambda v: CLASS_NAMES.index(key(v)))
    return df


def heldout_table(table, weights_dir, fold):
    j = json.load(open(os.path.join(weights_dir, f"ResNet34_fold{fold}_heldout.json")))
    t = table[table["ImageID_Tag"].isin(set(j["heldout_image_ids"]))].reset_index(drop=True)
    assert len(t) == len(j["heldout_image_ids"]), f"fold {fold}: {len(j['heldout_image_ids'])} ids, {len(t)} found"
    return t


def stratified_per_class(df, n_per_class, seed=0):
    parts = [g.sample(min(len(g), n_per_class), random_state=seed) for _, g in df.groupby("Label")]
    return pd.concat(parts).sort_index().reset_index(drop=True)


# ---- torch parts (lazy import) ----------------------------------------------------------------
def load_resnet34(weights_dir, fold, device):
    import torch, torch.nn as nn, torchvision.models as tvm
    m = tvm.resnet34(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 3)
    m.load_state_dict(torch.load(os.path.join(weights_dir, f"ResNet34_fold{fold}.pt"), map_location="cpu"))
    return m.to(device).eval()


def make_predict_fn(model, device, bs=64):
    """numpy [N,3,H,W] already ImageNet-normalised -> probs [N,3]. fp32."""
    import torch, torch.nn.functional as F
    @torch.no_grad()
    def f(xb):
        out = []
        for i in range(0, len(xb), bs):
            t = torch.from_numpy(np.ascontiguousarray(xb[i:i + bs])).to(device)
            out.append(F.softmax(model(t).float(), 1).cpu().numpy())
        return np.concatenate(out)
    return f


def gradcam_resnet(model, x, target):
    """Grad-CAM on layer4 (standard Selvaraju et al. 2017). x: 1x3xHxW tensor, normalised."""
    import torch, torch.nn.functional as F
    acts = {}
    h = model.layer4.register_forward_hook(lambda m, i, o: acts.setdefault("a", o))
    with torch.enable_grad():
        out = model(x)
        a = acts["a"]
        g = torch.autograd.grad(out[0, target], a)[0]
    h.remove()
    w = g.mean((2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return cam.detach().cpu().numpy().astype(np.float32)


def randomised_variants_resnet(model, seed=0):
    """Cascading re-initialisation from the classifier down to the first conv."""
    import copy, torch
    stages = [("fc", ["fc"]), ("fc+layer4", ["fc", "layer4"]), ("fc+layer4+3", ["fc", "layer4", "layer3"]),
              ("fc+layer4-2", ["fc", "layer4", "layer3", "layer2"]),
              ("all", ["fc", "layer4", "layer3", "layer2", "layer1", "conv1", "bn1"])]
    for name, mods in stages:
        torch.manual_seed(seed)
        m = copy.deepcopy(model)
        for mn in mods:
            for sub in getattr(m, mn).modules():
                if hasattr(sub, "reset_parameters"):
                    sub.reset_parameters()
        yield name, m.eval()
