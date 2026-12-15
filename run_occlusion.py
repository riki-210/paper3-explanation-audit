"""E5 (detector-free): for every Paper-2 run of one region, blank the outer frame vs an area-matched inner frame on ALL test images,
and record the true-class probability. Output: out/occlusion/<REGION>_<run tag>.npz  (arrays: paths, y, p_none, p_outer, p_inner).
usage: python run_occlusion.py --region XR_ELBOW"""
import argparse, glob, os
import numpy as np, torch
from p3 import data, model as Mdl, occlusion as O

ap = argparse.ArgumentParser()
ap.add_argument("--region", required=True)
ap.add_argument("--model-dir", default=os.path.expanduser("~/hf_cache/dinov2-base"))
ap.add_argument("--index-csv", default=os.path.expanduser("~/mediinsight_project/test_index.csv"))
ap.add_argument("--res", default=os.path.expanduser("~/mediinsight_project/results"))
ap.add_argument("--outer-width", type=float, default=0.04)
ap.add_argument("--inner-offset", type=float, default=0.20)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.makedirs("out/occlusion", exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = data.load_split(a.index_csv, a.region, "test", None, a.limit)
H = W = 224
m_out = O.ring_mask(H, W, 0.0, a.outer_width); m_in = O.matched_inner_ring(H, W, a.outer_width, a.inner_offset)
print(f"{a.region}: {len(df)} test images; outer ring {m_out.mean():.3f} of area, inner ring {m_in.mean():.3f}", flush=True)
X = np.stack([data.load_one(p, H) for p in df["image_path"]])     # held in memory once, reused for all runs
y = df["fracture_label"].values.astype(int)
runs = sorted(glob.glob(f"{a.res}/tier2_{a.region}_dinov2_base*_s[123]"))
print(len(runs), "runs", flush=True)
for rd in runs:
    tag = os.path.basename(rd)
    out = f"out/occlusion/{a.region}_{tag}.npz"
    if os.path.exists(out):
        continue
    net, S = Mdl.load_net(rd, a.model_dir, dev); pf = Mdl.make_predict_fn(net, dev, bs=64)
    p = {k: pf(arr)[np.arange(len(y)), y] for k, arr in
         (("none", X), ("outer", np.stack([O.occlude(x, m_out) for x in X])), ("inner", np.stack([O.occlude(x, m_in) for x in X])))}
    np.savez(out, paths=df["image_path"].values, y=y, p_none=p["none"], p_outer=p["outer"], p_inner=p["inner"])
    print(tag, {k: round(float(v.mean()), 3) for k, v in p.items()}, flush=True)
    del net
