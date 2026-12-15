"""Label-matched random-exclusion control for the elbow 'clean' retrain (Paper 3 occlusion exception).
Flagged set = studies whose images are listed in exclude_<REGION>.csv. Control draws, from the NON-flagged train+val studies of the same region,
the same number of studies per label (positive/negative study folder) as the flagged set, and picks, among N random candidate draws, the one whose
image counts per label are closest to the flagged set's. One draw per training seed (s1,s2,s3) so the control does not hinge on a single draw.
usage: python make_matched_random.py --index <mura_ehr_index.csv> --exclude results/label_cleaning/exclude_XR_ELBOW.csv --region XR_ELBOW --out-dir results/label_cleaning"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--index", required=True); ap.add_argument("--exclude", required=True)
ap.add_argument("--region", default="XR_ELBOW"); ap.add_argument("--out-dir", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3]); ap.add_argument("--candidates", type=int, default=2000)
a = ap.parse_args()

df = pd.read_csv(a.index)
df = df[(df["region"] == a.region) & (df["split"].isin(["train", "val", "valid", "validation"]))].copy()
df["study"] = df["image_path"].map(os.path.dirname)
df["lab"] = df["study"].map(lambda s: "positive" if s.endswith("_positive") else "negative")
ex = set(pd.read_csv(a.exclude)["image_path"].astype(str))
df["flagged"] = df["image_path"].isin(ex)
missing = len(ex) - int(df["flagged"].sum())
print(f"pool: {df.study.nunique()} studies, {len(df)} images; flagged: {df[df.flagged].study.nunique()} studies, {int(df.flagged.sum())} images; "
      f"flagged images not found in pool (e.g. test split): {missing}")
fl = df[df.flagged].groupby("lab").agg(studies=("study", "nunique"), images=("image_path", "count"))
print(fl)
cand = df[~df.flagged]
per = cand.groupby(["lab", "study"]).size().reset_index(name="n")
os.makedirs(a.out_dir, exist_ok=True)
for s in a.seeds:
    rng = np.random.RandomState(1000 + s); chosen = []; summ = {}
    for lab in ("positive", "negative"):
        pool = per[per.lab == lab].reset_index(drop=True); k = int(fl.loc[lab, "studies"]); target = int(fl.loc[lab, "images"])
        best, bd = None, 1e18
        for _ in range(a.candidates):
            idx = rng.choice(len(pool), k, replace=False); d = abs(int(pool.n.values[idx].sum()) - target)
            if d < bd: best, bd = idx, d
        chosen += list(pool.study.values[best]); summ[lab] = (k, int(pool.n.values[best].sum()), target)
    out = df[df.study.isin(chosen)][["image_path"]]
    p = os.path.join(a.out_dir, f"randexcl_match_{a.region}_s{s}.csv"); out.to_csv(p, index=False)
    print(f"seed {s}: wrote {p}: {len(out)} images; per label (studies, images, flagged images) = {summ}")
