"""E4b: how much of SHAP's seed instability is permutation-sampling noise?
For ONE trained model (Paper 2 run, seed 1) and the SAME images as run_explain, recompute superpixel SHAP with K different
permutation seeds (n_perm as in the main runs) and, on a subset, with a larger permutation budget. Output: out/shap_noise/<tag>.npz"""
import argparse, os, time, numpy as np, torch
from p3 import data, model as Mdl, explain as X

ap = argparse.ArgumentParser()
ap.add_argument("--region", required=True)
ap.add_argument("--variant", default="base")
ap.add_argument("--train-seed", type=int, default=1)
ap.add_argument("--model-dir", default=os.path.expanduser("~/hf_cache/dinov2-base"))
ap.add_argument("--index-csv", default=os.path.expanduser("~/mediinsight_project/test_index.csv"))
ap.add_argument("--res", default=os.path.expanduser("~/mediinsight_project/results"))
ap.add_argument("--n", type=int, default=100)           # same sampling as run_explain
ap.add_argument("--n-use", type=int, default=40)        # first images of that sample
ap.add_argument("--K", type=int, default=5)             # permutation seeds at the main budget
ap.add_argument("--n-perm", type=int, default=16)
ap.add_argument("--n-perm-hi", type=int, default=64)
ap.add_argument("--n-hi", type=int, default=20)         # images (of n-use) that also get a high-budget reference
ap.add_argument("--K-hi", type=int, default=2)
ap.add_argument("--out", default="out/shap_noise")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
tag = f"{a.region}_{a.variant}_s{a.train_seed}"
dst = os.path.join(a.out, tag + ".npz")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
run_dir = f"{a.res}/tier2_{a.region}_dinov2_{a.variant}_s{a.train_seed}"
net, S = Mdl.load_net(run_dir, a.model_dir, dev, eager=True)
pf = Mdl.make_predict_fn(net, dev)
df = data.stratified_sample(data.load_split(a.index_csv, a.region, "test", None, 0), a.n).head(a.n_use)
print(tag, len(df), "images", flush=True)
lo, hi, paths, tg = [], [], [], []
t0 = time.time()
for i, r in df.iterrows():
    x = data.load_one(r["image_path"], S)
    tgt = int(pf(x[None])[0].argmax())
    lo.append(np.stack([X.shap_superpixel(pf, x, tgt, n_perm=a.n_perm, seed=s).astype(np.float16) for s in range(a.K)]))
    if i < a.n_hi:
        hi.append(np.stack([X.shap_superpixel(pf, x, tgt, n_perm=a.n_perm_hi, seed=1000 + s).astype(np.float16) for s in range(a.K_hi)]))
    paths.append(r["image_path"]); tg.append(tgt)
    print(f"  {i+1}/{len(df)} {time.time()-t0:.0f}s", flush=True)
np.savez_compressed(dst, lo=np.stack(lo), hi=np.stack(hi) if hi else np.zeros(0), paths=np.array(paths), target=np.array(tg),
                    n_perm=a.n_perm, n_perm_hi=a.n_perm_hi)
print("done", dst)
