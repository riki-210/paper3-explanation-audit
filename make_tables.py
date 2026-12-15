"""Tables with 95% bootstrap CIs and Holm-corrected paired comparisons.
usage: python make_tables.py out/XR_ELBOW_base [out/XR_HAND_base ...] > tables.md
Per folder: runs (seeds / folds) are pooled by averaging each image over runs when the same image appears in several runs,
then the bootstrap resamples images."""
import glob, itertools, json, re, sys
import numpy as np, pandas as pd
from p3 import stats

METRICS = ["deletion_gain", "insertion_gain"]
args = sys.argv[1:]
master = None
if "--adni-master" in args:                      # CSV with ImageID and PTID, to cluster MRI scans by subject
    i = args.index("--adni-master"); master = pd.read_csv(args[i + 1]); del args[i:i + 2]
    master["image_id"] = "I" + master["ImageID"].astype(str).str.replace("I", "", regex=False).str.strip()
    ptid_of = dict(zip(master["image_id"], master["PTID"]))


def cluster_of(key):
    m = re.search(r"patient\d+", str(key))        # MURA: patient id is in the path
    if m: return m.group(0)
    if master is not None and key in ptid_of: return ptid_of[key]
    return str(key)                                 # fallback: each image its own cluster (warned below)


for folder in args:
    rows = []
    for f in sorted(glob.glob(f"{folder}/*.json")):
        j = json.load(open(f))
        if "rows" not in j:
            continue
        df = pd.DataFrame(j["rows"]); df["key"] = df.get("path", df.get("image_id")); rows.append(df)
    if not rows:
        continue
    df = pd.concat(rows)
    per_img = df.groupby("key").mean(numeric_only=True)
    cl = np.array([cluster_of(k) for k in per_img.index])
    note = f"{len(set(cl))} {'patients/subjects' if len(set(cl)) < len(cl) else 'clusters (NO patient grouping found; intervals may be too narrow)'}"
    methods = sorted({c.split("/")[0] for c in per_img.columns if c.count("/") == 2})
    print(f"\n### {folder}  ({len(rows)} runs, {len(per_img)} images, {note}; bootstrap resamples patients/subjects)\n")
    for bl in ("blur", "noise", "zero"):
        print(f"**baseline = {bl}**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)\n")
        print("| method | deletion gain | insertion gain |\n|---|---|---|")
        for m in methods:
            cells = []
            for met in METRICS:
                mean, lo, hi = stats.cluster_boot_ci(per_img[f"{m}/{bl}/{met}"].values, cl)
                cells.append(f"{mean:.3f} [{lo:.3f}, {hi:.3f}]")
            print(f"| {m} | " + " | ".join(cells) + " |")
        pairs = list(itertools.combinations(methods, 2))
        for met in METRICS:
            res = [stats.cluster_paired_boot_p(per_img[f"{a}/{bl}/{met}"].values, per_img[f"{b}/{bl}/{met}"].values, cl) for a, b in pairs]
            adj = stats.holm([p for _, p in res])
            print(f"\n{met}, paired differences (Holm-adjusted p):  " +
                  "; ".join(f"{a} - {b} = {d:+.3f} (p={q:.3g})" for (a, b), (d, _), q in zip(pairs, res, adj)))
        print()
