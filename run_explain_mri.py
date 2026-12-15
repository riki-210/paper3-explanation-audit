"""MRI counterpart of run_explain.py: one call = one Paper-1 fold model, evaluated on its own held-out scans.
Writes <out>/ResNet34_fold<k>.json in the same schema, so analyse.py (faithfulness, border, sanity tables) works unchanged."""
import argparse, json, os, time
import numpy as np, torch
from p3 import mri, explain as X, metrics as M

ap = argparse.ArgumentParser()
ap.add_argument("--project-root", required=True)      # ~/adni_project/data/ADNI_Project
ap.add_argument("--processed-root", required=True)    # ~/adni_project/data/processed
ap.add_argument("--weights-dir", required=True)       # .../checkpoints/run_nobias_keepw/final
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--n-per-class", type=int, default=30)
ap.add_argument("--n-sanity", type=int, default=30)
ap.add_argument("--shap-perm", type=int, default=16)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
table = mri.build_table(a.project_root, a.processed_root)
held = mri.heldout_table(table, a.weights_dir, a.fold)
df = mri.stratified_per_class(held, a.n_per_class)
if a.limit: df = df.head(a.limit)
net = mri.load_resnet34(a.weights_dir, a.fold, dev)
pf = mri.make_predict_fn(net, dev)
tag = f"ResNet34_fold{a.fold}"
print(f"{tag}: {len(held)} held-out scans, explaining {len(df)} ({df['Label'].value_counts().to_dict()})", flush=True)


def maps_for(model, x_t, x_np, tgt):
    return {"gradcam": mri.gradcam_resnet(model, x_t, tgt),
            "shap": X.shap_superpixel(mri.make_predict_fn(model, dev), x_np, tgt, g=8, n_perm=a.shap_perm)}


rows, store, t0 = [], {"gradcam": [], "shap": []}, time.time()
for i, r in df.iterrows():
    x_np = mri.normalise(mri.load_triplet(r["Local_NPY_Path"]))
    x_t = torch.from_numpy(x_np)[None].to(dev)
    p = pf(x_np[None])[0]; tgt = int(p.argmax())
    row = {"i": int(i), "image_id": r["ImageID_Tag"], "y": int(r["Label"]), "pred": tgt, "p_pred": float(p[tgt]),
           "correct": bool(tgt == int(r["Label"]))}
    for m, amap in maps_for(net, x_t, x_np, tgt).items():
        store[m].append(amap.astype(np.float16))
        row[f"{m}/border_mass"] = M.border_mass(amap)
        for bk in ("zero", "blur", "noise"):
            for k, v in M.faithfulness(pf, x_np, amap, tgt, baseline_kind=bk).items():
                row[f"{m}/{bk}/{k}"] = v
    rows.append(row)
    if i % 10 == 0: print(f"  {i+1}/{len(df)}  {time.time()-t0:.0f}s", flush=True)

san = {}
sub = df.head(a.n_sanity)
ref = np.stack([store["gradcam"][j].astype(np.float32) for j in range(len(sub))])
for name, rnet in mri.randomised_variants_resnet(net):
    cs = []
    for j, r in sub.iterrows():
        x_np = mri.normalise(mri.load_triplet(r["Local_NPY_Path"]))
        cam = mri.gradcam_resnet(rnet, torch.from_numpy(x_np)[None].to(dev), rows[j]["pred"])
        cs.append(M.rank_corr(cam, ref[j]))
    san[name] = {"gradcam": float(np.mean(cs))}
    print("  sanity", name, san[name], flush=True)

json.dump({"tag": tag, "region": "ADNI", "n": len(rows), "rows": rows, "sanity": san}, open(os.path.join(a.out, tag + ".json"), "w"))
np.savez_compressed(os.path.join(a.out, tag + "_maps.npz"), **{m: np.stack(v) for m, v in store.items()},
                    pred=np.array([r["pred"] for r in rows]), y=np.array([r["y"] for r in rows]))
print("done", tag, f"{time.time()-t0:.0f}s")
