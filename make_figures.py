"""Paper 3 figures, drawn from the result files in out/. Run from the paper3 folder (cluster, `fm` env is fine, numpy/pandas/matplotlib only):
    python make_figures.py --adni-master $HOME/adni_project/data/ADNI_Project/results/adni_image_master_CN_EMCI_LMCI.csv
Writes figs/fig1_faithfulness, fig2_sanity, fig3_stability, fig4_planted, fig5_localisation, fig6_occlusion, fig7_layer_sweep (.png 300 dpi and .pdf).
Every figure is wrapped separately: a missing input prints 'skipped' and the others still draw.
Colours: one fixed colour per explanation method (validated categorical palette, same in every figure); controls and baselines are grey.
Error bars: 95% bootstrap CIs resampling patients/subjects (p3.stats.cluster_boot_ci)."""
import argparse, glob, json, os, re, sys, traceback
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from p3 import stats, noise, metrics as M

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="figs"); ap.add_argument("--res", default="out")
ap.add_argument("--adni-master", default=""); ap.add_argument("--only", default="")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
COL = {"gradcam": "#2a78d6", "rollout": "#eb6834", "shap": "#1baf7a", "gradact": "#6250d6", "centre_prior": "#7a7974", "random": "#bdbcb6"}
LAB = {"gradcam": "Grad-CAM", "rollout": "Attention rollout", "shap": "Superpixel SHAP", "gradact_L-2": "Grad x act., layer -2",
       "gradact_L-6": "Grad x act., layer -6", "centre_prior": "Centre prior", "random": "Random map"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
                     "pdf.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False})
REG = [("Elbow", "XR_ELBOW"), ("Hand", "XR_HAND"), ("Shoulder", "XR_SHOULDER")]
master = None
if a.adni_master and os.path.exists(a.adni_master):
    m = pd.read_csv(a.adni_master); m["image_id"] = "I" + m["ImageID"].astype(str).str.replace("I", "", regex=False).str.strip()
    master = dict(zip(m["image_id"], m["PTID"]))


def cluster_of(key):
    mm = re.search(r"patient\d+", str(key))
    if mm: return mm.group(0)
    if master and key in master: return str(master[key])
    return str(key)


def save(fig, name):
    for ext in ("png", "pdf"): fig.savefig(os.path.join(a.out, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig); print("wrote", os.path.join(a.out, name + ".png"))


def ci(x, cl):
    return stats.cluster_boot_ci(np.asarray(x, float), np.asarray(cl))


def panel_letter(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")


def bars(ax, groups, series, vals, lo, hi, colors, hatches=None, width=0.8):
    """groups: tick labels; series: names; vals[s][g]; thin bars with a gap, error bars in ink."""
    ns = len(series); w = width / ns
    for si, s in enumerate(series):
        x = np.arange(len(groups)) - width / 2 + w * (si + 0.5)
        hz = bool(hatches and hatches[si])
        ax.bar(x, vals[si], w * 0.86, facecolor="white" if hz else colors[si], hatch=(hatches[si] if hz else None), edgecolor=colors[si] if hz else "white",
               linewidth=0.9 if hz else 0.6, zorder=2)
        ax.errorbar(x, vals[si], yerr=[np.array(vals[si]) - np.array(lo[si]), np.array(hi[si]) - np.array(vals[si])], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5, zorder=3)
    ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels(groups)


# ------------------------------------------------------------------------------------------------ 1. faithfulness
def load_runs(folder):
    rows = []
    for f in sorted(glob.glob(f"{folder}/*.json")):
        j = json.load(open(f))
        if "rows" not in j: continue
        df = pd.DataFrame(j["rows"]); df["key"] = df["path"] if "path" in df else df["image_id"]; rows.append(df)
    df = pd.concat(rows); per = df.groupby("key").mean(numeric_only=True)
    return per, np.array([cluster_of(k) for k in per.index]), len(rows)


def fig_faith():
    doms = [(n, f"{a.res}/{r}_base") for n, r in REG] + [("MRI (ADNI)", f"{a.res}/ADNI_mri")]
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.9), sharey="row")
    for c, (name, folder) in enumerate(doms):
        per, cl, nr = load_runs(folder)
        methods = [m for m in ("gradcam", "rollout", "shap") if f"{m}/blur/deletion_gain" in per.columns]
        for r, met in enumerate(("deletion_gain", "insertion_gain")):
            ax = axes[r, c]; vals, lo, hi = [], [], []
            for m in methods:
                v = [ci(per[f"{m}/{b}/{met}"].values, cl) for b in ("blur", "noise", "zero")]
                vals.append([x[0] for x in v]); lo.append([x[1] for x in v]); hi.append([x[2] for x in v])
            bars(ax, ["blur", "noise", "zero"], methods, vals, lo, hi, [COL[m] for m in methods])
            ax.axhline(0, color=INK2, lw=0.8, zorder=1)
            if r == 0: ax.set_title(f"{name}\n({nr} runs, {len(set(cl))} {'subjects' if 'ADNI' in name else 'patients'})", fontsize=8)
            if c == 0: ax.set_ylabel(("Deletion" if r == 0 else "Insertion") + " gain\nover random order")
            if r == 1: ax.set_xlabel("replacement baseline")
    fig.legend(handles=[Patch(color=COL[m], label=LAB[m]) for m in ("gradcam", "rollout", "shap")], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.02, 1, 1)); save(fig, "fig1_faithfulness")


# ------------------------------------------------------------------------------------------------ 2. randomisation sanity
def fig_sanity():
    doms = [(n, f"{a.res}/{r}_base") for n, r in REG] + [("MRI (ADNI)", f"{a.res}/ADNI_mri")]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=True)
    for ax, (name, folder) in zip(axes, doms):
        S = [json.load(open(f))["sanity"] for f in sorted(glob.glob(f"{folder}/*.json")) if "sanity" in json.load(open(f))]
        S = [s for s in S if s]; levels = list(S[0].keys()); methods = [m for m in ("gradcam", "rollout", "shap") if m in S[0][levels[0]]]
        for m in methods:
            M_ = np.array([[s[l][m] for l in levels] for s in S]); x = np.arange(len(levels))
            ax.fill_between(x, M_.min(0), M_.max(0), color=COL[m], alpha=0.15, lw=0)
            ax.plot(x, M_.mean(0), color=COL[m], lw=1.6, marker="o", ms=4, mec="white", mew=0.8, label=LAB[m])
        ax.axhline(0, color=INK2, lw=0.8); ax.set_ylim(-0.3, 1.05); ax.set_title(f"{name} ({len(S)} runs)", fontsize=8)
        ax.set_xticks(np.arange(len(levels))); ax.set_xticklabels(levels, rotation=35, ha="right")
    axes[0].set_ylabel("rank correlation with the\ntrained-model map")
    h = [Line2D([0], [0], color=COL[m], lw=1.6, marker="o", ms=4, label=LAB[m]) for m in ("gradcam", "rollout")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12)); fig.supxlabel("layers re-initialised, progressively (right = whole network)", y=-0.02, fontsize=8)
    fig.tight_layout(); save(fig, "fig2_sanity")


# ------------------------------------------------------------------------------------------------ 3. stability
def cross_seed(folder):
    """Mean rank correlation between models trained with different seeds on the SAME images: parsed from analysis.txt (analyse.py output) when present,
    otherwise recomputed from the saved maps (same calculation as analyse.py)."""
    p = os.path.join(folder, "analysis.txt")
    if os.path.exists(p):
        t = open(p).read(); out = {}
        for m in ("gradcam", "rollout", "shap"):
            mm = re.search(rf"^{m}\s+rank-corr ([-\d.]+)", t, re.M)
            if mm: out[m] = float(mm.group(1))
        if len(out) == 3: return out
    import itertools
    tags = sorted(glob.glob(f"{folder}/*_maps.npz")); out = {}
    ids = {t: [r.get("path") or r.get("image_id") for r in json.load(open(t.replace("_maps.npz", ".json")))["rows"]] for t in tags}
    for m in ("gradcam", "rollout", "shap"):
        cs = []
        for A, B in itertools.combinations(tags, 2):
            a_, b_ = np.load(A), np.load(B)
            if m in a_ and ids[A] == ids[B]:
                cs += [M.rank_corr(x, y) for x, y in zip(a_[m].astype(np.float32), b_[m].astype(np.float32))]
        out[m] = float(np.mean(cs))
    return out


def fig_stability():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [3, 1.35]})
    cross = {m: [] for m in ("gradcam", "rollout", "shap")}; cl_, ch_ = [], []; cc = []; names = []
    for name, reg in REG:
        names.append(name); got = cross_seed(f"{a.res}/{reg}_base")
        for m in cross: cross[m].append(got[m])
        Z = np.load(f"{a.res}/shap_noise/{reg}_base_s1.npz", allow_pickle=True); lo = Z["lo"].astype(np.float32)
        cl = np.array([cluster_of(p) for p in Z["paths"]]); rc = np.array([noise.pair_stats(x)[0] for x in lo]); cc.append(ci(rc, cl))
    vals = [cross["gradcam"], cross["rollout"], cross["shap"], [c[0] for c in cc]]
    bars(a1, names, ["g", "r", "s", "n"], vals, vals[:3] + [[c[1] for c in cc]], vals[:3] + [[c[2] for c in cc]],
         [COL["gradcam"], COL["rollout"], COL["shap"], COL["shap"]], hatches=[None, None, None, "////"])
    a1.set_ylim(0, 1); a1.set_ylabel("mean rank correlation"); a1.set_title("X-ray: same images, models trained with different seeds", fontsize=8); panel_letter(a1, "a")
    t = open(f"{a.res}/seed_stab_mri_fold1.md").read(); mri = {}
    for m in ("gradcam", "shap"):
        mm = re.search(rf"\|\s*{m}\s*\|\s*\d+\s*\|\s*([-\d.]+)\s*\[([-\d.]+),\s*([-\d.]+)\]", t); mri[m] = tuple(float(x) for x in mm.groups())
    mm = re.search(r"sampling-noise ceiling.*?rank corr ([-\d.]+) \[([-\d.]+), ([-\d.]+)\]", t); mri["ceil"] = tuple(float(x) for x in mm.groups())
    ser = ["gradcam", "shap", "ceil"]
    bars(a2, ["MRI, fold 1\n(5 seeds)"], ser, [[mri[s][0]] for s in ser], [[mri[s][1]] for s in ser], [[mri[s][2]] for s in ser],
         [COL["gradcam"], COL["shap"], COL["shap"]], hatches=[None, None, "////"], width=0.8)
    a2.set_ylim(0, 1); a2.set_title("MRI", fontsize=8); panel_letter(a2, "b")
    fig.legend(handles=[Patch(color=COL["gradcam"], label="Grad-CAM"), Patch(color=COL["rollout"], label="Attention rollout"), Patch(color=COL["shap"], label="SHAP"),
                        Patch(facecolor="white", edgecolor=COL["shap"], hatch="////", label="SHAP, one model, different permutation seeds (sampler noise)")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07)); fig.tight_layout(rect=(0, 0.02, 1, 1)); save(fig, "fig3_stability")


# ------------------------------------------------------------------------------------------------ 4. planted marker
def planted_rows(files, region_of):
    R = []
    for f in sorted(files):
        j = json.load(open(f)); R.append({"rel": j["shortcut_reliance"], "rho": j["rho"], "grp": region_of(f, j), **{m: v["frac_gt2"] for m, v in j["marker_mass_ratio"].items()}})
    return pd.DataFrame(R)


def fig_planted():
    X = planted_rows(glob.glob(f"{a.res}/planted/planted_XR_*.json"), lambda f, j: j["region"][3:].title())
    M_ = planted_rows(glob.glob(f"{a.res}/planted_mri/planted_MRI_*.json"), lambda f, j: f"fold {j['fold']}")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [3, 2]}, sharey=True)
    rng = np.random.RandomState(0); marks = ["o", "s", "^"]
    for ax, D, meths, title, letter in ((axes[0], X, ("gradcam", "rollout", "shap"), f"X-ray ({len(X)} runs)", "a"), (axes[1], M_, ("gradcam", "shap"), f"MRI ({len(M_)} runs)", "b")):
        rhos = sorted(D.rho.unique()); grps = sorted(D.grp.unique()); w = 0.78 / len(meths)
        for gi, rho in enumerate(rhos):
            for mi, m in enumerate(meths):
                s = D[D.rho == rho]; x0 = gi - 0.39 + w * (mi + 0.5)
                for _, r in s.iterrows():
                    ax.scatter(x0 + rng.uniform(-w * 0.28, w * 0.28), r[m], s=22, marker=marks[grps.index(r.grp)], color=COL[m], edgecolor="white", linewidth=0.5, zorder=3)
                ax.plot([x0 - w * 0.34, x0 + w * 0.34], [s[m].median()] * 2, color=INK, lw=1.4, zorder=4)
        ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        def rl(r):
            lo_, hi_ = D[D.rho == r].rel.min(), D[D.rho == r].rel.max()
            return f"{lo_:.2f}" if abs(hi_ - lo_) < 0.005 else f"{lo_:.2f}-{hi_:.2f}"
        ax.set_xticks(range(len(rhos))); ax.set_xticklabels([f"rho {r}\nreliance\n{rl(r)}" for r in rhos], fontsize=7)
        ax.set_ylim(-0.04, 1.1); ax.set_xlim(-0.5, len(rhos) - 0.5); ax.set_title(title, fontsize=8); panel_letter(ax, letter); ax.set_xlabel("marker-label agreement rho (and the reliance it produced)")
        ax.legend(handles=[Line2D([0], [0], marker=marks[i], color="none", markerfacecolor=INK2, markeredgecolor="white", ms=6, label=g) for i, g in enumerate(grps)], loc="center left", bbox_to_anchor=(0.0, 0.74 if letter == "a" else 0.30), fontsize=6.5, ncol=3, handletextpad=0.1, columnspacing=0.8)
    axes[0].set_ylabel("share of images with marker mass ratio > 2"); axes[0].text(0.01, 0.52, "detected if > 50% of images", fontsize=6.5, color=INK2, transform=axes[0].get_yaxis_transform(), va="bottom")
    fig.legend(handles=[Patch(color=COL[m], label=LAB[m]) for m in ("gradcam", "rollout", "shap")] + [Line2D([0], [0], color=INK, lw=1.4, label="median over runs")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05)); fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, "fig4_planted")


# ------------------------------------------------------------------------------------------------ 5. localisation
def loc_frame(size):
    """Grad-CAM and SHAP from the localisation runs; rollout, controls and the validation-selected layer from the sweep (same sampled test images, same seed)."""
    parts = []
    f = f"{a.res}/graz_loc_fast_s1_{size}/graz_loc_per_image.csv"
    if os.path.exists(f): P = pd.read_csv(f); parts.append(P[P.method == "gradcam"])
    g = f"{a.res}/graz_loc_s1_{size}/graz_loc_per_image.csv"
    if os.path.exists(g): G = pd.read_csv(g); parts.append(G[G.method == "shap"])
    sw = f"{a.res}/graz_sweep_s1_{size}/sweep_test.csv"
    if os.path.exists(sw): W = pd.read_csv(sw); parts.append(W[W.method.isin(["sel_layer", "rollout", "centre_prior", "random"])])
    return pd.concat(parts) if parts else None


def fig_loc():
    methods = ["gradcam", "rollout", "shap", "sel_layer", "centre_prior", "random"]
    colors = [COL["gradcam"], COL["rollout"], COL["shap"], COL["gradact"], COL["centre_prior"], COL["random"]]
    D = {s: loc_frame(s) for s in (224, 448)}; D = {s: d for s, d in D.items() if d is not None}
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1), sharey=False)
    for ax, met, ttl, letter in ((axes[0], "pointing", "Strongest pixel inside the box", "a"), (axes[1], "top20_precision", "Top 20% of pixels inside the box\n(ceiling about 0.135)", "b"),
                                 (axes[2], "topA_precision", "Top-box-area precision\n(chance 0.026, ceiling 1)", "c")):
        w = 0.8 / len(D)
        for si, (size, d) in enumerate(D.items()):
            vals, lo, hi = [], [], []
            for m in methods:
                s = d[d.method == m]
                if len(s) == 0 or met not in s or s[met].isna().all(): vals.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
                v = ci(s[met].values, s.patient.values); vals.append(v[0]); lo.append(v[1]); hi.append(v[2])
            x = np.arange(len(methods)) - 0.4 + w * (si + 0.5)
            ax.bar(x, np.nan_to_num(vals), w * 0.86, color=colors, hatch=("////" if size == 224 else None), edgecolor="white", linewidth=0.6, zorder=2)
            ax.errorbar(x, vals, yerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5, zorder=3)
        ax.set_xticks(range(len(methods))); ax.set_xticklabels(["Grad-\nCAM", "Roll-\nout", "SHAP", "Grad×act\nL-3 (sel.)", "Centre\nprior", "Random"], fontsize=6.3)
        ax.set_title(ttl, fontsize=8); panel_letter(ax, letter); ax.set_ylim(0, None)
    axes[0].set_ylabel("share / precision (95% CI over patients)")
    fig.legend(handles=[Patch(facecolor="white", edgecolor=INK2, hatch="////", label="224 px model"), Patch(facecolor=INK2, edgecolor=INK2, label="448 px model")][: len(D)],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03)); fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, "fig5_localisation")


# ------------------------------------------------------------------------------------------------ 6. occlusion
def fig_occ():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.7, 1]})
    labels, groups, vals, lo, hi = [], [], [], [], []
    for name, reg in REG:
        for var, pat in (("base", "dinov2_base_s"), ("clean", "dinov2_base_clean_s"), ("randexcl", "dinov2_base_randexcl_s"), ("randmatch", "dinov2_base_randmatch_s")):
            fs = sorted(glob.glob(f"{a.res}/occlusion/{reg}_tier2_{reg}_{pat}[123].npz"))
            if not fs: continue
            Z = [np.load(f, allow_pickle=True) for f in fs]
            do = np.mean([z["p_none"] - z["p_outer"] for z in Z], 0); di = np.mean([z["p_none"] - z["p_inner"] for z in Z], 0)
            cl = np.array([cluster_of(p) for p in Z[0]["paths"]]); v = ci(do - di, cl)
            labels.append(var); groups.append(name); vals.append(v[0]); lo.append(v[1]); hi.append(v[2])
    x = np.arange(len(labels)); a1.bar(x, vals, 0.62, color=COL["centre_prior"], edgecolor="white", zorder=2)
    a1.errorbar(x, vals, yerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5, zorder=3)
    a1.axhline(0, color=INK2, lw=0.8); a1.set_xticks(x); a1.set_xticklabels(labels, fontsize=6, rotation=35, ha="right")
    for g in dict.fromkeys(groups):
        idx = [i for i, gg in enumerate(groups) if gg == g]; a1.text(np.mean(idx), -0.30, g, transform=a1.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color=INK)
    a1.set_xlabel(" ", labelpad=14); a1.set_ylabel("outer-frame drop minus inner-frame drop\n(true-class probability)")
    a1.set_title("X-ray: DINOv2, 3 seeds per bar", fontsize=8); panel_letter(a1, "a")
    z = {k: [] for k in ("p_none", "p_outer_grey", "p_inner_grey", "p_innermatch_grey", "p_outer_black", "p_inner_black", "p_innermatch_black", "ptid")}
    for f in sorted(glob.glob(f"{a.res}/occlusion_mri/occ_fold*.npz")):
        Z = np.load(f, allow_pickle=True)
        for k in z: z[k].append(Z[k])
    z = {k: np.concatenate(v) for k, v in z.items()}; rows = []
    for fill in ("grey", "black"):
        for kind, key in (("same area", f"p_inner_{fill}"), ("content-matched", f"p_innermatch_{fill}")):
            d = (z["p_none"] - z[f"p_outer_{fill}"]) - (z["p_none"] - z[key]); v = ci(d, z["ptid"]); rows.append((f"{fill}\n{kind.replace('content-matched', 'matched')}", *v))
    x = np.arange(len(rows)); a2.bar(x, [r[1] for r in rows], 0.62, color=COL["centre_prior"], edgecolor="white", zorder=2)
    a2.errorbar(x, [r[1] for r in rows], yerr=[[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5, zorder=3)
    a2.axhline(0, color=INK2, lw=0.8); a2.set_xticks(x); a2.set_xticklabels([r[0] for r in rows], fontsize=6.5); a2.set_xlabel("fill / inner-frame definition", fontsize=7)
    a2.set_title(f"MRI: {len(z['ptid'])} held-out scans", fontsize=8); panel_letter(a2, "b")
    fig.tight_layout(); save(fig, "fig6_occlusion")


# ------------------------------------------------------------------------------------------------ 7. layer sweep
def fig_sweep():
    sizes = [s for s in (224, 448) if os.path.exists(f"{a.res}/graz_sweep_s1_{s}/sweep_test.csv")]
    if not sizes: print("skipped fig7: no sweep results yet"); return
    D0 = {s: pd.read_csv(f"{a.res}/graz_sweep_s1_{s}/sweep_test.csv") for s in sizes}
    mets = [("pointing", "pointing: strongest pixel inside the box")] + ([("topA_precision", "top-box-area precision")] if all("topA_precision" in d for d in D0.values()) else [])
    fig, axes = plt.subplots(len(mets), len(sizes), figsize=(3.7 * len(sizes), 2.6 * len(mets)), sharey="row", squeeze=False)
    for r_, (met, ylab) in enumerate(mets):
        for c_, size in enumerate(sizes):
            ax = axes[r_, c_]; D = D0[size]; ks = list(range(1, 13)); vals, lo, hi = [], [], []
            for k in ks:
                s = D[D.method == f"L-{k}"]; v = ci(s[met].values, s.patient.values); vals.append(v[0]); lo.append(v[1]); hi.append(v[2])
            ax.fill_between(ks, lo, hi, color=COL["gradact"], alpha=0.18, lw=0); ax.plot(ks, vals, color=COL["gradact"], lw=1.6, marker="o", ms=4, mec="white", mew=0.8)
            for m, st_ in (("centre_prior", (0, (4, 3))), ("rollout", "-"), ("random", ":")):
                s = D[D.method == m]
                if len(s) == 0: continue
                v = ci(s[met].values, s.patient.values); ax.axhline(v[0], color=COL[m], lw=1.2, ls=st_)
                ax.text(12.4, v[0] + {"centre_prior": 0.0, "rollout": 0.035, "random": -0.035}[m] * (ax.get_ylim()[1] - ax.get_ylim()[0]) / 0.8, LAB[m].replace("Attention ", ""), color=COL[m] if m == "rollout" else INK2, fontsize=6.5, va="center")
            ax.set_xlim(0.5, 12.5); ax.set_xticks(ks); ax.annotate("selected (validation)", (3, vals[2]), xytext=(5.2, vals[2] + 0.03), fontsize=6.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6), va="center")
            if r_ == 0: ax.set_title(f"{size} px model", fontsize=8)
            if c_ == 0: ax.set_ylabel(ylab, fontsize=7.5); panel_letter(ax, "ab"[r_] if r_ < 2 else "c")
            if r_ == len(mets) - 1: ax.set_xlabel("layer k (hidden_states[-k]; 1 = last block output)")
    fig.tight_layout(); save(fig, "fig7_layer_sweep")


FIGS = {"faith": fig_faith, "sanity": fig_sanity, "stability": fig_stability, "planted": fig_planted, "loc": fig_loc, "occ": fig_occ, "sweep": fig_sweep}
for name, fn in FIGS.items():
    if a.only and name not in a.only.split(","): continue
    try: fn()
    except Exception as e:
        print(f"skipped {name}: {type(e).__name__}: {e}"); traceback.print_exc(limit=2)
