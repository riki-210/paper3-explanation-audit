"""Localisation plausibility: do explanations of the GRAZ fracture classifier point at the annotated fracture box?
Only TEST images with label 1 and >=1 fracture box. Metrics per image/method: pointing game (argmax inside box), box mass ratio
(mass share / box area share; 1 = chance), top-20%-pixel overlap with the box (precision). Controls: centre-Gaussian prior, uniform-random map.
usage: python graz/graz_localization.py --run-dir out/graz_dino_s1 --model-dir ~/hf_cache/dinov2-base --out out/graz_loc --n 200 --shap-perm 8"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from graz_common import load_table, read_boxes, box_mask, load_img
from p3 import model as Mdl, explain as X, metrics as M, stats as St

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/mediinsight_project/data/GRAZPEDWRI-DX"))
ap.add_argument("--index-csv", default=os.path.expanduser("~/mediinsight_project/data/graz_index.csv"))
ap.add_argument("--run-dir", required=True); ap.add_argument("--model-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=200); ap.add_argument("--shap-perm", type=int, default=8); ap.add_argument("--shap-g", type=int, default=14)
ap.add_argument("--summarise-only", action="store_true", help="summarise graz_loc_per_image.csv already in --out, no model"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no-shap", action="store_true", help="skip SHAP (fast: Grad-CAM, signed Grad-CAM, rollout, controls)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
if not a.summarise_only:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, S = Mdl.load_net(a.run_dir, a.model_dir, dev, eager=True); pf = Mdl.make_predict_fn(net, dev)
    df = load_table(a.root, a.index_csv, "test")
    df = df[df.label == 1].copy(); df["boxes"] = df["stem"].map(lambda s: read_boxes(a.root, s)); df = df[df.boxes.map(len) > 0]
    print("test fracture-positive images with a fracture box:", len(df), "patients:", df.patient.nunique(), flush=True)
    df = df.sample(min(a.n, len(df)), random_state=a.seed).reset_index(drop=True)
    yy, xx = np.mgrid[0:S, 0:S]; centre = np.exp(-(((yy - S / 2) / (S * .25)) ** 2 + ((xx - S / 2) / (S * .25)) ** 2) / 2).astype(np.float32)
    rng = np.random.RandomState(a.seed); rows = []; t0 = time.time()


    def score(amap, bm):
        amap = np.asarray(amap, np.float32); a_pos = np.clip(amap, 0, None)
        pt = bool(bm[np.unravel_index(np.argmax(amap), amap.shape)])
        area = bm.mean()
        mr = float(a_pos[bm].sum() / a_pos.sum() / area) if a_pos.sum() > 0 else 0.0
        k = int(0.2 * amap.size); top = np.zeros(amap.size, bool); top[np.argsort(amap.ravel())[::-1][:k]] = True
        prec = float((top.reshape(amap.shape) & bm).sum() / k)
        return pt, mr, prec, float(area)


    for i, r in df.iterrows():
        x_np = load_img(r["path"], S); x_t = torch.from_numpy(x_np)[None].to(dev); bm = box_mask(r["boxes"], S)
        p = pf(x_np[None])[0]
        maps = {"gradcam": X.gradcam(net, x_t, 1), "gradcam_signed": X.gradcam(net, x_t, 1, relu=False), "token_gradact": X.token_gradact(net, x_t, 1), "gradact_L-2": X.layer_gradact(net, x_t, 1, -2), "gradact_L-6": X.layer_gradact(net, x_t, 1, -6), "rollout": X.rollout(net, x_t)}
        if not a.no_shap: maps["shap"] = X.shap_superpixel(pf, x_np, 1, g=a.shap_g, n_perm=a.shap_perm)
        maps["centre_prior"] = centre; maps["random"] = rng.rand(S, S).astype(np.float32)
        for m, amap in maps.items():
            pt, mr, prec, area = score(amap, bm)
            rows.append({"i": i, "stem": r["stem"], "patient": r["patient"], "method": m, "pointing": int(pt), "mass_ratio": mr, "top20_precision": prec,
                         "box_area": area, "p_fracture": float(p[1])})
        if i % 10 == 0:
            print(f"  {i+1}/{len(df)} {time.time()-t0:.0f}s", flush=True); pd.DataFrame(rows).to_csv(os.path.join(a.out, "graz_loc_per_image.csv"), index=False)

if a.summarise_only: R = pd.read_csv(os.path.join(a.out, "graz_loc_per_image.csv"))
else: R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, "graz_loc_per_image.csv"), index=False)
print("\nmethod | pointing | mass ratio | top20 precision (95% CI over patients) | box area share (mean) | chance pointing = mean box area")
METHODS = [m for m in ["gradcam", "gradcam_signed", "token_gradact", "gradact_L-2", "gradact_L-6", "rollout", "shap"] if m in set(R.method)]
for m in METHODS + ["centre_prior", "random"]:
    s = R[R.method == m]; out = [m]
    for c in ("pointing", "mass_ratio", "top20_precision"):
        mu, lo, hi = St.cluster_boot_ci(s[c].values, s.patient.values); out.append(f"{mu:.3f} [{lo:.3f},{hi:.3f}]")
    out.append(f"{s.box_area.mean():.3f}"); print(" | ".join(out))
print("\npaired difference vs centre prior (patient-clustered bootstrap):")
c = R[R.method == "centre_prior"].set_index("i")
for m in METHODS:
    s = R[R.method == m].set_index("i")
    for k in ("pointing", "top20_precision"):
        d, p = St.cluster_paired_boot_p(s[k].values, c.loc[s.index, k].values, s.patient.values); print(f"{m} {k}: diff {d:+.3f} p={p:.4f}")
print("\nempty maps (positive mass = 0), share of images:")
for m in METHODS: print(m, round((R[R.method == m].mass_ratio == 0).mean(), 3))
