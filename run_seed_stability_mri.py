"""MRI seed stability (E4-MRI): the same fold-1 held-out scans explained by ResNet34 models that differ ONLY in the training seed
(seed 42 = run_nobias_keepw, 43-46 = run_seed43..46; identical folds, recipe and held-out scans). Grad-CAM and superpixel SHAP (g=8, n_perm=16, one
permutation seed) maps, all pairs of models, rank correlation and top-20% IoU per scan, subject-clustered bootstrap CI.
Also reports (a) pairs restricted to scans where the two models predict the same class, (b) the SHAP sampling-noise ceiling on the SAME scans
(from out/shap_noise_mri/ResNet34_fold<k>.npz, same 39-scan selection): two independent runs of SHAP on ONE model.
usage (adni env): python run_seed_stability_mri.py --project-root ... --processed-root ... --ckpt-root .../checkpoints --fold 1 --out out/seed_stab_mri"""
import argparse, itertools, os, time
import numpy as np, torch
from p3 import mri, explain as X, metrics as M, stats as St

ap = argparse.ArgumentParser()
ap.add_argument("--project-root", required=True); ap.add_argument("--processed-root", required=True)
ap.add_argument("--ckpt-root", required=True)
ap.add_argument("--dirs", default="42=run_nobias_keepw,43=run_seed43,44=run_seed44,45=run_seed45,46=run_seed46")
ap.add_argument("--fold", type=int, default=1)
ap.add_argument("--n-per-class", type=int, default=30); ap.add_argument("--n-use-per-class", type=int, default=13)
ap.add_argument("--n-perm", type=int, default=16); ap.add_argument("--noise-npz", default="out/shap_noise_mri/ResNet34_fold{fold}.npz")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default="out/seed_stab_mri")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
runs = [(int(s), os.path.join(a.ckpt_root, d, "final")) for s, d in (kv.split("=") for kv in a.dirs.split(","))]
table = mri.build_table(a.project_root, a.processed_root)
held = mri.heldout_table(table, runs[0][1], a.fold)
for s, wd in runs[1:]:
    h2 = mri.heldout_table(table, wd, a.fold)
    assert set(h2.ImageID_Tag) == set(held.ImageID_Tag), f"held-out scans of seed {s} differ from seed {runs[0][0]}"
df = mri.stratified_per_class(held, a.n_per_class).groupby("Label", group_keys=False).head(a.n_use_per_class).reset_index(drop=True)
if a.limit: df = df.head(a.limit)
print(len(df), "scans; models:", [s for s, _ in runs], flush=True)
X_np = [mri.normalise(mri.load_triplet(p)) for p in df["Local_NPY_Path"]]
maps = {"gradcam": [], "shap": []}; pred = []; t0 = time.time()
for s, wd in runs:
    net = mri.load_resnet34(wd, a.fold, dev); pf = mri.make_predict_fn(net, dev)
    G, S, P = [], [], []
    for x in X_np:
        tgt = int(pf(x[None])[0].argmax()); P.append(tgt)
        G.append(mri.gradcam_resnet(net, torch.from_numpy(x)[None].to(dev), tgt).astype(np.float16))
        S.append(X.shap_superpixel(pf, x, tgt, g=8, n_perm=a.n_perm, seed=0).astype(np.float16))
    maps["gradcam"].append(np.stack(G)); maps["shap"].append(np.stack(S)); pred.append(P)
    print(f"  seed {s}: done {time.time()-t0:.0f}s  acc on explained scans = {np.mean(np.array(P) == df.Label.values):.3f}", flush=True)
pred = np.array(pred); ptid = df["PTID"].values.astype(str)
np.savez_compressed(os.path.join(a.out, f"maps_fold{a.fold}.npz"), gradcam=np.stack(maps["gradcam"]), shap=np.stack(maps["shap"]), pred=pred,
                    label=df.Label.values, ptid=ptid, seeds=np.array([s for s, _ in runs]))
pairs = list(itertools.combinations(range(len(runs)), 2))
print(f"\n{len(pairs)} model pairs, {len(df)} scans. chance top-20% IoU about 0.11.")
print("| method | pairs | rank corr (all scans) [95% CI] | top-20% IoU [95% CI] | rank corr, same predicted class | share of scan-pairs with same prediction |\n|---|---|---|---|---|---|")
res = {}
for m in ("gradcam", "shap"):
    rc, io, same = [], [], []
    for i, j in pairs:
        rc.append([M.rank_corr(maps[m][i][k].astype(np.float32), maps[m][j][k].astype(np.float32)) for k in range(len(df))])
        io.append([M.topk_iou(maps[m][i][k].astype(np.float32), maps[m][j][k].astype(np.float32)) for k in range(len(df))])
        same.append(pred[i] == pred[j])
    rc, io, same = np.array(rc), np.array(io), np.array(same)
    r_s = rc.mean(0); i_s = io.mean(0)                       # per scan, mean over pairs
    a1 = St.cluster_boot_ci(r_s, ptid); a2 = St.cluster_boot_ci(i_s, ptid)
    rs = rc[same]; res[m] = (a1[0], a2[0])
    print(f"| {m} | {len(pairs)} | {a1[0]:.3f} [{a1[1]:.3f}, {a1[2]:.3f}] | {a2[0]:.3f} [{a2[1]:.3f}, {a2[2]:.3f}] | {rs.mean():.3f} | {same.mean():.2f} |")
nz = a.noise_npz.format(fold=a.fold)
if os.path.exists(nz):
    z = np.load(nz, allow_pickle=True); lo = z["lo"].astype(np.float32)           # scans x K x H x W
    if len(lo) == len(df):
        K = lo.shape[1]; c = [np.mean([M.rank_corr(lo[k, p], lo[k, q]) for p, q in itertools.combinations(range(K), 2)]) for k in range(len(df))]
        io_ = [np.mean([M.topk_iou(lo[k, p], lo[k, q]) for p, q in itertools.combinations(range(K), 2)]) for k in range(len(df))]
        n1 = St.cluster_boot_ci(np.array(c), ptid); n2 = St.cluster_boot_ci(np.array(io_), ptid)
        print(f"\nSHAP sampling-noise ceiling on the same scans (one model, {K} permutation seeds): rank corr {n1[0]:.3f} [{n1[1]:.3f}, {n1[2]:.3f}], IoU {n2[0]:.3f} [{n2[1]:.3f}, {n2[2]:.3f}]")
        print("cross-seed SHAP rank corr below the ceiling = the extra instability comes from the models, not from the sampler.")
    else:
        print("noise file has", len(lo), "scans, this run", len(df), ": ceiling not computed")
else:
    print("no noise file at", nz)
