"""usage: python summarise_shap_noise_mri.py > shap_noise_mri.md   (adni env or fm env; numpy only)"""
import glob, numpy as np
from p3 import stats, noise
print("| fold | scans | within-model rank corr [95% CI] | within-model top-20% IoU | agreement with 64-perm reference (rank corr / IoU) |\n|---|---|---|---|---|")
for f in sorted(glob.glob("out/shap_noise_mri/ResNet34_fold*.npz")):
    Z = np.load(f, allow_pickle=True); lo = Z["lo"].astype(np.float32); cl = Z["ptid"]
    ps = np.array([noise.pair_stats(m) for m in lo]); m = stats.cluster_boot_ci(ps[:, 0], cl)
    conv = "n/a"
    if Z["hi"].size:
        hi = Z["hi"].astype(np.float32); cv = np.array([noise.convergence(lo[i], hi[i]) for i in range(len(hi))])
        conv = f"{cv[:,0].mean():.2f} / {cv[:,1].mean():.2f}"
    print(f"| {f.split('fold')[-1][:-4]} | {len(lo)} | {m[0]:.2f} [{m[1]:.2f}, {m[2]:.2f}] | {ps[:,1].mean():.2f} | {conv} |")
