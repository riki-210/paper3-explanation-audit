"""E4b-MRI: SHAP permutation-sampling noise for the Paper 1 ResNet34 (one fold model, same held-out scans as run_explain_mri).
Recomputes superpixel SHAP for the SAME scans with K permutation seeds (main budget) and, on a subset, K-hi seeds at a larger
budget. Output: out/shap_noise_mri/ResNet34_fold<k>.npz   (run with the adni env)"""
import argparse, os, time, numpy as np, torch
from p3 import mri, explain as X

ap = argparse.ArgumentParser()
ap.add_argument("--project-root", required=True); ap.add_argument("--processed-root", required=True)
ap.add_argument("--weights-dir", required=True); ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--n-per-class", type=int, default=30)      # same sample as run_explain_mri
ap.add_argument("--n-use-per-class", type=int, default=13)  # first scans of each class from that sample (39 in total)
ap.add_argument("--K", type=int, default=5); ap.add_argument("--n-perm", type=int, default=16)
ap.add_argument("--n-perm-hi", type=int, default=64); ap.add_argument("--n-hi", type=int, default=15)
ap.add_argument("--K-hi", type=int, default=2); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", default="out/shap_noise_mri")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
table = mri.build_table(a.project_root, a.processed_root)
held = mri.heldout_table(table, a.weights_dir, a.fold)
df = mri.stratified_per_class(held, a.n_per_class)
df = df.groupby("Label", group_keys=False).head(a.n_use_per_class).reset_index(drop=True)
if a.limit: df = df.head(a.limit)
net = mri.load_resnet34(a.weights_dir, a.fold, dev); pf = mri.make_predict_fn(net, dev)
tag = f"ResNet34_fold{a.fold}"; print(tag, len(df), "scans", flush=True)
lo, hi, tg, t0 = [], [], [], time.time()
for i, r in df.iterrows():
    x = mri.normalise(mri.load_triplet(r["Local_NPY_Path"])); tgt = int(pf(x[None])[0].argmax())
    lo.append(np.stack([X.shap_superpixel(pf, x, tgt, g=8, n_perm=a.n_perm, seed=s).astype(np.float16) for s in range(a.K)]))
    if i < a.n_hi:
        hi.append(np.stack([X.shap_superpixel(pf, x, tgt, g=8, n_perm=a.n_perm_hi, seed=1000 + s).astype(np.float16) for s in range(a.K_hi)]))
    tg.append(tgt); print(f"  {i+1}/{len(df)} {time.time()-t0:.0f}s", flush=True)
np.savez_compressed(os.path.join(a.out, tag + ".npz"), lo=np.stack(lo), hi=np.stack(hi) if hi else np.zeros(0),
                    ptid=df["PTID"].values.astype(str), label=df["Label"].values, target=np.array(tg),
                    n_perm=a.n_perm, n_perm_hi=a.n_perm_hi)
print("done", tag)
