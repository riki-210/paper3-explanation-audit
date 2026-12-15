"""Faithfulness of the GRAZ localisation maps (plausibility is not faithfulness): deletion / insertion of the validation-selected
gradient x activation layer, attention rollout and the centre prior, on the SAME test images as graz_layer_sweep.py (same --n, --seed).
Deletion gain = AUC(random order) - AUC(map order) (positive = better than chance); insertion gain = AUC(map) - AUC(random order). Grid g=16, 11 steps,
three replacement baselines (blur, noise, zero), fracture-positive images only, target = fracture class.
Extra reference: probability drop when the annotated box itself is replaced by the baseline vs the same-size box at 5 random positions.
The layer is fixed in advance from the validation sweep (--layer 3) and is NOT re-selected here.
usage: python graz/graz_faithfulness.py --run-dir out/graz_dino_s1_224 --model-dir ~/hf_cache/dinov2-base --out out/graz_faith_s1_224 --layer 3 --n 200 --seed 1"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from graz_common import box_mask, load_img
from graz_layer_sweep import positives
from p3 import model as Mdl, explain as X, metrics as M, stats as St

BASES = ("blur", "noise", "zero")


def box_drop(pf, x, bm, kind, rng, target=1):
    b = M.make_baseline(x, kind, 0); p0 = float(pf(x[None])[0, target])
    xd = np.where(bm[None], b, x); d_box = p0 - float(pf(xd[None])[0, target])
    H, W = bm.shape; ys, xs = np.where(bm); h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1; dr = []
    for _ in range(5):
        r0, c0 = rng.randint(0, max(1, H - h)), rng.randint(0, max(1, W - w)); m = np.zeros_like(bm); m[r0:r0 + h, c0:c0 + w] = True
        dr.append(p0 - float(pf(np.where(m[None], b, x)[None])[0, target]))
    return p0, d_box, float(np.mean(dr))


def summarise(R, B):
    for scope, sel in (("all fracture-positive test images", R.p0 > -1), ("only images the model scores as fracture (p0 > 0.5)", R.p0 > 0.5)):
        print(f"\n{scope}: n images = {R[sel].i.nunique()}\nmethod | baseline | deletion gain | insertion gain (95% CI over patients)")
        for m in ("layer", "rollout", "centre_prior"):
            for bk in BASES:
                s = R[sel & (R.method == m) & (R.baseline == bk)]
                if len(s) == 0: continue
                dd = St.cluster_boot_ci(s.deletion_gain.values, s.patient.values); ii = St.cluster_boot_ci(s.insertion_gain.values, s.patient.values)
                print(f"{m} | {bk} | {dd[0]:+.3f} [{dd[1]:+.3f},{dd[2]:+.3f}] | {ii[0]:+.3f} [{ii[1]:+.3f},{ii[2]:+.3f}]")
        print("paired difference layer minus centre prior / rollout (patient-clustered bootstrap)")
        for ref in ("centre_prior", "rollout"):
            for bk in BASES:
                for k in ("deletion_gain", "insertion_gain"):
                    L = R[sel & (R.method == "layer") & (R.baseline == bk)].set_index("i"); C = R[sel & (R.method == ref) & (R.baseline == bk)].set_index("i")
                    idx = L.index.intersection(C.index)
                    if len(idx): d, p = St.cluster_paired_boot_p(L.loc[idx, k].values, C.loc[idx, k].values, L.loc[idx, "patient"].values); print(f"layer-{ref} {bk} {k}: {d:+.3f} p={p:.4f}")
    print("\nprobability drop when the annotated box is replaced by the baseline vs a same-size box at random positions")
    for bk in BASES:
        s = B[B.baseline == bk]; a1 = St.cluster_boot_ci(s.box_drop.values, s.patient.values); a2 = St.cluster_boot_ci(s.random_box_drop.values, s.patient.values)
        print(f"{bk}: box {a1[0]:+.3f} [{a1[1]:+.3f},{a1[2]:+.3f}]; random box {a2[0]:+.3f} [{a2[1]:+.3f},{a2[2]:+.3f}]; mean p0 {s.p0.mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/mediinsight_project/data/GRAZPEDWRI-DX"))
    ap.add_argument("--index-csv", default=os.path.expanduser("~/mediinsight_project/data/graz_index.csv"))
    ap.add_argument("--run-dir", required=True); ap.add_argument("--model-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=3); ap.add_argument("--n", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.summarise_only:
        R = pd.read_csv(os.path.join(a.out, "faith.csv")); B = pd.read_csv(os.path.join(a.out, "box_drop.csv")); print(f"images in the saved CSV: {R.i.nunique()}"); summarise(R, B); return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, S = Mdl.load_net(a.run_dir, a.model_dir, dev, eager=True); pf = Mdl.make_predict_fn(net, dev, bs=64)
    yy, xx = np.mgrid[0:S, 0:S]; centre = np.exp(-(((yy - S / 2) / (S * .25)) ** 2 + ((xx - S / 2) / (S * .25)) ** 2) / 2).astype(np.float32)
    dt = positives(a.root, a.index_csv, "test", a.n, a.seed)
    if a.limit: dt = dt.head(a.limit)
    print(f"test images {len(dt)} (patients {dt.patient.nunique()}); layer L-{a.layer}", flush=True)
    rows, brows = [], []; rng = np.random.RandomState(a.seed); t0 = time.time()
    for i, r in dt.iterrows():
        x_np = load_img(r["path"], S); x_t = torch.from_numpy(x_np)[None].to(dev); bm = box_mask(r["boxes"], S)
        maps = {"layer": X.layer_maps(net, x_t, 1)[a.layer], "rollout": X.rollout(net, x_t), "centre_prior": centre}
        for m, amap in maps.items():
            for bk in BASES:
                f = M.faithfulness(pf, x_np, amap, 1, baseline_kind=bk, g=16, steps=11, seed=a.seed)
                rows.append({"i": i, "patient": r["patient"], "method": m, "baseline": bk, "p0": f["p0"], "deletion_gain": f["deletion_gain"], "insertion_gain": f["insertion_gain"],
                             "comp20": f["comprehensiveness@20"], "suff20": f["sufficiency@20"]})
        for bk in BASES:
            p0, db, dr = box_drop(pf, x_np, bm, bk, rng); brows.append({"i": i, "patient": r["patient"], "baseline": bk, "p0": p0, "box_drop": db, "random_box_drop": dr})
        if i % 10 == 0:
            print(f"  {i+1}/{len(dt)} {time.time()-t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "faith.csv"), index=False); pd.DataFrame(brows).to_csv(os.path.join(a.out, "box_drop.csv"), index=False)
    R = pd.DataFrame(rows); B = pd.DataFrame(brows); R.to_csv(os.path.join(a.out, "faith.csv"), index=False); B.to_csv(os.path.join(a.out, "box_drop.csv"), index=False)
    summarise(R, B)



if __name__ == "__main__":
    main()
