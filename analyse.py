"""Aggregate run_explain outputs: faithfulness tables (random-corrected), seed stability, sanity curve, border mass."""
import glob, json, sys, itertools
import numpy as np, pandas as pd
from p3 import metrics as M
d = sys.argv[1]
rows, san = [], []
for f in sorted(glob.glob(f"{d}/*.json")):
    j = json.load(open(f))
    if "rows" not in j: continue
    df = pd.DataFrame(j["rows"]); df["tag"] = j["tag"]; rows.append(df)
    for k, v in j["sanity"].items():
        for m, r in v.items(): san.append({"tag": j["tag"], "level": k, "method": m, "rank_corr": r})
df = pd.concat(rows)
long = []
for c in df.columns:
    p = c.split("/")
    if len(p) == 3 and p[2] in ("deletion_gain", "insertion_gain", "comprehensiveness@20", "sufficiency@20"):
        long.append(df[["tag", c]].rename(columns={c: "v"}).assign(method=p[0], baseline=p[1], metric=p[2]))
L = pd.concat(long)
print("== faithfulness (mean over images; gains >0 beat random ordering) ==")
print(L.groupby(["metric", "method", "baseline"]).v.mean().unstack("baseline").round(3).to_string())
print("\n== border (outer 10%) attribution mass ==")
print(df.melt(id_vars=["tag"], value_vars=[c for c in df.columns if c.endswith("border_mass")]).groupby(["variable"]).value.mean().round(3).to_string())
print("\n== randomisation sanity (rank corr vs trained-model map; ~0 at 'all' is good) ==")
print(pd.DataFrame(san).groupby(["method", "level"]).rank_corr.mean().unstack("level").round(3).to_string())
print("\n== seed stability (same images, different seeds) ==")
tags = sorted(glob.glob(f"{d}/*_maps.npz"))
def ids_of(npz):
    j = json.load(open(npz.replace("_maps.npz", ".json")))
    return [r.get("path") or r.get("image_id") for r in j["rows"]]
for m in ("gradcam", "rollout", "shap"):
    cs, ious, npairs = [], [], 0
    for A, B in itertools.combinations(tags, 2):
        a_, b_ = np.load(A), np.load(B)
        if m not in a_ or ids_of(A) != ids_of(B):      # only compare maps of the SAME images
            continue
        npairs += 1
        for x, y in zip(a_[m].astype(np.float32), b_[m].astype(np.float32)):
            cs.append(M.rank_corr(x, y)); ious.append(M.topk_iou(x, y))
    if cs: print(f"{m:8s} rank-corr {np.mean(cs):.3f}  top-20% IoU {np.mean(ious):.3f}  (pairs={npairs}; chance IoU about 0.11)")
if not any(True for _ in tags) or len(tags) < 2:
    print("fewer than 2 runs: no stability estimate")
