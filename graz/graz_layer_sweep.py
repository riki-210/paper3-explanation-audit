"""Layer sweep + pre-specified combinations for the GRAZ localisation test (selection on VALIDATION images, evaluation on TEST images).
Maps per image: gradient x activation at every layer k=1..12 (hidden_states[-k]), attention rollout, and parameter-free combinations of
max-normalised maps: avg_all (k=1-12), avg_k1-4, avg_k5-8, avg_k9-12, and (best validation layer) x rollout / + rollout. Controls: centre-Gaussian, random.
Protocol: (1) the single layer with the highest VALIDATION pointing rate is selected (ties: higher top-20% precision); (2) the full sweep, the
selected layer and the combinations are reported on TEST; paired tests against the centre prior only for the selected layer, rollout and the combinations.
usage: python graz/graz_layer_sweep.py --run-dir out/graz_dino_s1_224 --model-dir ~/hf_cache/dinov2-base --out out/graz_sweep_s1_224 --n 200"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from graz_common import load_table, read_boxes, box_mask, load_img
from p3 import model as Mdl, explain as X, stats as St

K = list(range(1, 13))
GROUPS = {"avg_all": K, "avg_k1-4": [1, 2, 3, 4], "avg_k5-8": [5, 6, 7, 8], "avg_k9-12": [9, 10, 11, 12]}


def norm_pos(m):
    m = np.clip(np.asarray(m, np.float32), 0, None); mx = m.max()
    return m / mx if mx > 0 else m


def score(amap, bm):
    amap = np.asarray(amap, np.float32); a_pos = np.clip(amap, 0, None)
    pt = bool(bm[np.unravel_index(np.argmax(amap), amap.shape)]); area = bm.mean()
    mr = float(a_pos[bm].sum() / a_pos.sum() / area) if a_pos.sum() > 0 else 0.0
    k = int(0.2 * amap.size); top = np.zeros(amap.size, bool); top[np.argsort(amap.ravel())[::-1][:k]] = True
    kA = max(1, int(bm.sum())); idx = np.argpartition(-amap.ravel(), kA - 1)[:kA]; topA = float(bm.ravel()[idx].mean())   # top-A pixels, A = box size (ceiling 1, chance = box share)
    return pt, mr, float((top.reshape(amap.shape) & bm).sum() / k), float(area), topA


def base_maps(net, x_t):
    lm = X.layer_maps(net, x_t, 1); maps = {f"L-{k}": lm[k] for k in K}; maps["rollout"] = X.rollout(net, x_t)
    nm = {k: norm_pos(lm[k]) for k in K}
    for g, ks in GROUPS.items(): maps[g] = np.mean([nm[k] for k in ks], 0)
    return maps, nm


def run_split(net, S, df, tag, out_dir, sel_layer, centre, rng, dev):
    rows = []; t0 = time.time()
    for i, r in df.iterrows():
        x_np = load_img(r["path"], S); x_t = torch.from_numpy(x_np)[None].to(dev); bm = box_mask(r["boxes"], S)
        maps, nm = base_maps(net, x_t)
        if sel_layer is not None:
            ro = norm_pos(maps["rollout"]); sl = nm[sel_layer]
            maps["sel_x_rollout"] = sl * ro; maps["sel_plus_rollout"] = 0.5 * (sl + ro); maps["sel_layer"] = maps[f"L-{sel_layer}"]
        maps["centre_prior"] = centre; maps["random"] = rng.rand(S, S).astype(np.float32)
        for m, amap in maps.items():
            pt, mr, prec, area, tA = score(amap, bm)
            rows.append({"i": i, "stem": r["stem"], "patient": r["patient"], "method": m, "pointing": int(pt), "mass_ratio": mr, "top20_precision": prec, "topA_precision": tA, "box_area": area})
        if i % 10 == 0:
            print(f"  [{tag}] {i+1}/{len(df)} {time.time()-t0:.0f}s", flush=True); pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"sweep_{tag}.csv"), index=False)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(out_dir, f"sweep_{tag}.csv"), index=False); return R


def positives(root, index_csv, split, n, seed):
    df = load_table(root, index_csv, split)
    df = df[df.label == 1].copy(); df["boxes"] = df["stem"].map(lambda s: read_boxes(root, s)); df = df[df.boxes.map(len) > 0]
    return df.sample(min(n, len(df)), random_state=seed).reset_index(drop=True)


def table(R, methods, title):
    print(f"\n{title}\nmethod | pointing | mass ratio | top20 precision | top-box-area precision (95% CI over patients) | empty maps")
    for m in methods:
        s = R[R.method == m]; out = [m]
        for c in ("pointing", "mass_ratio", "top20_precision", "topA_precision"):
            mu, lo, hi = St.cluster_boot_ci(s[c].values, s.patient.values); out.append(f"{mu:.3f} [{lo:.3f},{hi:.3f}]")
        out.append(f"{(s.mass_ratio == 0).mean():.3f}"); print(" | ".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/mediinsight_project/data/GRAZPEDWRI-DX"))
    ap.add_argument("--index-csv", default=os.path.expanduser("~/mediinsight_project/data/graz_index.csv"))
    ap.add_argument("--run-dir", required=True); ap.add_argument("--model-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, S = Mdl.load_net(a.run_dir, a.model_dir, dev, eager=True)
    yy, xx = np.mgrid[0:S, 0:S]; centre = np.exp(-(((yy - S / 2) / (S * .25)) ** 2 + ((xx - S / 2) / (S * .25)) ** 2) / 2).astype(np.float32)
    rng = np.random.RandomState(a.seed)
    dv = positives(a.root, a.index_csv, "validation", a.n, a.seed); dt = positives(a.root, a.index_csv, "test", a.n, a.seed)
    print(f"validation images {len(dv)} (patients {dv.patient.nunique()}), test images {len(dt)} (patients {dt.patient.nunique()})", flush=True)
    Rv = run_split(net, S, dv, "val", a.out, None, centre, rng, dev)
    g = Rv[Rv.method.isin([f"L-{k}" for k in K])].groupby("method")[["pointing", "top20_precision"]].mean()
    best = g.sort_values(["pointing", "top20_precision"], ascending=False).index[0]; sel = int(best.split("-")[1])
    table(Rv, [f"L-{k}" for k in K] + ["rollout"] + list(GROUPS) + ["centre_prior", "random"], "VALIDATION (used only to select the layer)")
    print(f"\nselected on validation: {best} (pointing {g.loc[best, 'pointing']:.3f})", flush=True)
    Rt = run_split(net, S, dt, "test", a.out, sel, centre, rng, dev)
    methods = [f"L-{k}" for k in K] + ["rollout"] + list(GROUPS) + ["sel_layer", "sel_x_rollout", "sel_plus_rollout", "centre_prior", "random"]
    table(Rt, methods, f"TEST (selected layer = {best}; sel_layer = that layer). top-box-area precision = share of the top-A pixels inside the box, A = box size (added after seeing that top-20% precision has a ceiling of about 0.135)")
    print("\nTEST: paired difference vs centre prior (patient-clustered bootstrap); only the selected layer, rollout and the combinations are tested")
    c = Rt[Rt.method == "centre_prior"].set_index("i")
    for m in ["sel_layer", "rollout"] + list(GROUPS) + ["sel_x_rollout", "sel_plus_rollout"]:
        s = Rt[Rt.method == m].set_index("i")
        for k in ("pointing", "top20_precision", "topA_precision"):
            d, p = St.cluster_paired_boot_p(s[k].values, c.loc[s.index, k].values, s.patient.values); print(f"{m} {k}: diff {d:+.3f} p={p:.4f}")


if __name__ == "__main__":
    main()
