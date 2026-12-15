"""E1-E3, E5: explanation faithfulness, model-randomisation sanity, seed stability inputs, edge/border mass.
One call = one Paper-2 run directory (region, variant, seed). Output: <out>/<tag>.json + <tag>_maps.npz"""
import argparse, json, os, time
import numpy as np, torch
from p3 import data, model as Mdl, explain as X, metrics as M, sanity

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)            # .../tier2_XR_ELBOW_dinov2_base_s1
ap.add_argument("--model-dir", required=True)          # local HF dinov2-base folder
ap.add_argument("--index-csv", required=True)          # data/test_index.csv
ap.add_argument("--data-root", default=None)
ap.add_argument("--region", required=True)             # XR_ELBOW ...
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--n-sanity", type=int, default=30)
ap.add_argument("--shap-perm", type=int, default=16)
ap.add_argument("--methods", default="gradcam,rollout,shap")
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
tag = os.path.basename(os.path.normpath(a.run_dir))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net, S = Mdl.load_net(a.run_dir, a.model_dir, dev, eager=True)
pf = Mdl.make_predict_fn(net, dev)
df = data.stratified_sample(data.load_split(a.index_csv, a.region, "test", a.data_root, a.limit), a.n)
methods = a.methods.split(",")
print(f"{tag}: {len(df)} images, size {S}, methods {methods}", flush=True)


def maps_for(model, x_t, x_np, tgt, which):
    out = {}
    if "gradcam" in which: out["gradcam"] = X.gradcam(model, x_t, tgt)
    if "rollout" in which: out["rollout"] = X.rollout(model, x_t)
    if "shap" in which: out["shap"] = X.shap_superpixel(Mdl.make_predict_fn(model, dev), x_np, tgt, n_perm=a.shap_perm)
    return out


rows, store = [], {m: [] for m in methods}
t0 = time.time()
for i, r in df.iterrows():
    x_np = data.load_one(r["image_path"], S)
    x_t = torch.from_numpy(x_np)[None].to(dev)
    p = pf(x_np[None])[0]; tgt = int(p.argmax())
    maps = maps_for(net, x_t, x_np, tgt, methods)
    row = {"i": int(i), "path": r["image_path"], "y": int(r["fracture_label"]), "pred": tgt, "p_pred": float(p[tgt])}
    for m, amap in maps.items():
        store[m].append(amap.astype(np.float16))
        row[f"{m}/border_mass"] = M.border_mass(amap)
        for bk in ("zero", "blur", "noise"):
            for k, v in M.faithfulness(pf, x_np, amap, tgt, baseline_kind=bk).items():
                row[f"{m}/{bk}/{k}"] = v
    rows.append(row)
    if i % 10 == 0: print(f"  {i+1}/{len(df)}  {time.time()-t0:.0f}s", flush=True)

# --- E3: cascading randomisation (gradcam, rollout) on the first n_sanity images ---
san = {}
sub = df.head(a.n_sanity)
ref = {m: np.stack([store[m][j].astype(np.float32) for j in range(len(sub))]) for m in ("gradcam", "rollout") if m in methods}
for name, rnet in sanity.randomised_variants(net):
    res = {m: [] for m in ref}
    for j, r in sub.iterrows():
        x_np = data.load_one(r["image_path"], S)
        x_t = torch.from_numpy(x_np)[None].to(dev)
        tgt = rows[j]["pred"]
        mm = maps_for(rnet, x_t, x_np, tgt, [m for m in ref])
        for m in ref:
            res[m].append(M.rank_corr(mm[m], ref[m][j]))
    san[name] = {m: float(np.mean(v)) for m, v in res.items()}
    print("  sanity", name, san[name], flush=True)
    del rnet

json.dump({"tag": tag, "region": a.region, "n": len(rows), "rows": rows, "sanity": san}, open(os.path.join(a.out, tag + ".json"), "w"))
np.savez_compressed(os.path.join(a.out, tag + "_maps.npz"), **{m: np.stack(v) for m, v in store.items()},
                    pred=np.array([r["pred"] for r in rows]), y=np.array([r["y"] for r in rows]))
print("done", tag, f"{time.time()-t0:.0f}s")
