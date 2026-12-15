"""MRI faithfulness with subject-clustered 95% CIs. Run in paper3 (adni master path as in make_figures)."""
import glob, json, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p3 import stats as St
master = sys.argv[1]; d = sys.argv[2] if len(sys.argv) > 2 else "out/ADNI_mri"
m = pd.read_csv(master); m["image_id"] = "I" + m["ImageID"].astype(str).str.replace("I", "", regex=False).str.strip()
pt = dict(zip(m["image_id"], m["PTID"]))
R = pd.concat([pd.DataFrame(json.load(open(f))["rows"]) for f in sorted(glob.glob(f"{d}/ResNet34_fold?.json"))])
R["subj"] = R["image_id"].map(pt); print(f"{len(R)} scans, {R.subj.nunique()} subjects, unmapped {R.subj.isna().sum()}")
R = R.dropna(subset=["subj"])
print("| baseline | metric | Grad-CAM | SHAP | SHAP minus Grad-CAM [95% CI] , p |\n|---|---|---|---|---|")
for b in ("blur", "noise", "zero"):
    for k in ("deletion_gain", "insertion_gain"):
        g, s = R[f"gradcam/{b}/{k}"].values, R[f"shap/{b}/{k}"].values; c = R.subj.values
        a1 = St.cluster_boot_ci(g, c); a2 = St.cluster_boot_ci(s, c); dd, p = St.cluster_paired_boot_p(s, g, c); dc = St.cluster_boot_ci(s - g, c)
        print(f"| {b} | {k} | {a1[0]:.3f} [{a1[1]:.3f}, {a1[2]:.3f}] | {a2[0]:.3f} [{a2[1]:.3f}, {a2[2]:.3f}] | {dd:+.3f} [{dc[1]:+.3f}, {dc[2]:+.3f}], p={p:.4f} |")
