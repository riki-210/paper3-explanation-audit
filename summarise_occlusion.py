"""usage: python summarise_occlusion.py > occlusion.md   -- per region x variant: drop in true-class probability when the outer vs inner frame
is blanked (paired, averaged over seeds per image, patient-level bootstrap)."""
import glob, re
import numpy as np
from p3 import stats

print("| region | variant | drop, outer frame | drop, inner frame (same area) | outer minus inner [95% CI] |\n|---|---|---|---|---|")
for reg in ("XR_ELBOW", "XR_HAND", "XR_SHOULDER"):
    for var, pat in (("base", "dinov2_base_s"), ("clean", "dinov2_base_clean_s"), ("randexcl", "dinov2_base_randexcl_s"), ("randmatch", "dinov2_base_randmatch_s")):
        fs = sorted(glob.glob(f"out/occlusion/{reg}_tier2_{reg}_{pat}[123].npz"))
        if not fs:
            continue
        Z = [np.load(f, allow_pickle=True) for f in fs]
        do = np.mean([z["p_none"] - z["p_outer"] for z in Z], 0)
        di = np.mean([z["p_none"] - z["p_inner"] for z in Z], 0)
        cl = np.array([re.search(r"patient\d+", str(p)).group(0) for p in Z[0]["paths"]])
        d = do - di
        m1 = stats.cluster_boot_ci(do, cl); m2 = stats.cluster_boot_ci(di, cl); m3 = stats.cluster_boot_ci(d, cl)
        print(f"| {reg[3:].title()} | {var} ({len(fs)} seeds) | {m1[0]:+.3f} | {m2[0]:+.3f} | {m3[0]:+.3f} [{m3[1]:+.3f}, {m3[2]:+.3f}] |")
