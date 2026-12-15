"""usage: python summarise_shap_noise.py > shap_noise.md
Per region: SHAP agreement between permutation seeds on the same model and image (rank corr, top-20% IoU), convergence with a
higher budget, and the cross-TRAINING-seed values from out/<REGION>_base/analysis.txt for comparison. Patient-level bootstrap CIs."""
import glob, re, numpy as np
from p3 import stats, noise

print("| region | within-model rank corr [95% CI] | within-model top-20% IoU | agreement with 64-perm reference (rank corr / IoU) | cross-training-seed rank corr / IoU (main run) |\n|---|---|---|---|---|")
for reg in ("XR_ELBOW", "XR_HAND", "XR_SHOULDER"):
    f = f"out/shap_noise/{reg}_base_s1.npz"
    try:
        Z = np.load(f, allow_pickle=True)
    except FileNotFoundError:
        continue
    lo = Z["lo"].astype(np.float32); cl = np.array([re.search(r"patient\d+", str(p)).group(0) for p in Z["paths"]])
    ps = np.array([noise.pair_stats(m) for m in lo]); rc, iou = ps[:, 0], ps[:, 1]
    m = stats.cluster_boot_ci(rc, cl)
    conv = "n/a"
    if Z["hi"].size:
        hi = Z["hi"].astype(np.float32); n = len(hi)
        cv = np.array([noise.convergence(lo[i], hi[i]) for i in range(n)]); conv = f"{cv[:,0].mean():.2f} / {cv[:,1].mean():.2f}"
    cross = "n/a"
    try:
        t = open(f"out/{reg}_base/analysis.txt").read()
        mm = re.search(r"shap\s+rank-corr ([-\d.]+)\s+top-20% IoU ([-\d.]+)", t); cross = f"{mm.group(1)} / {mm.group(2)}"
    except Exception:
        pass
    print(f"| {reg[3:].title()} ({len(lo)} images, {lo.shape[1]} perm seeds) | {m[0]:.2f} [{m[1]:.2f}, {m[2]:.2f}] | {iou.mean():.2f} | {conv} | {cross} |")
