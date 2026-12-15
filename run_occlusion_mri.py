"""E5-MRI (detector-free edge probe, same logic as the X-ray run_occlusion.py): for every held-out scan of the Paper-1 ResNet34 fold models,
blank (a) the outer frame and (b) an area-matched inner frame, and record the true-class probability and the predicted class.
Two fills, both fixed in advance:
  grey  = 0 in ImageNet-normalised space (dataset-mean grey, the fill used for X-ray);
  black = raw intensity 0 (the scanner background value). If the border already is black background, 'black' removes nothing there.
The script also reports how much of each frame is background (raw intensity <= 0.02), so the result can be read against that.
Content-matched variant (added 4 Nov, after the first run showed the outer frame is 64% background): for each scan the inner frame is widened until it covers the
same number of NON-background pixels (raw > bg-thresh in any of the 3 slices) as the outer frame. Reported as 'matched' rows.
Uses ALL held-out scans of the chosen folds (no subsampling), subject-clustered bootstrap.
usage (adni env): python run_occlusion_mri.py --project-root ... --processed-root ... --weights-root .../checkpoints/run_nobias_keepw/final --folds 1,2,3,4,5 --out out/occlusion_mri"""
import argparse, os, time
import numpy as np, torch
from p3 import mri, occlusion as O, stats as St

ap = argparse.ArgumentParser()
ap.add_argument("--project-root", required=True); ap.add_argument("--processed-root", required=True)
ap.add_argument("--weights-root", required=True, help="dir that holds ResNet34_fold<k>.pt and _heldout.json")
ap.add_argument("--folds", default="1,2,3,4,5"); ap.add_argument("--outer-width", type=float, default=0.04)
ap.add_argument("--inner-offset", type=float, default=0.20); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--bg-thresh", type=float, default=0.02); ap.add_argument("--out", default="out/occlusion_mri")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H, W = mri.IMG_SIZE
m_out = O.ring_mask(H, W, 0.0, a.outer_width); m_in = O.matched_inner_ring(H, W, a.outer_width, a.inner_offset)
print(f"image {H}x{W}; outer frame {m_out.mean():.3f} of area, inner frame {m_in.mean():.3f}", flush=True)
blackc = mri.normalise(np.zeros((3, 1, 1), np.float32)).reshape(3, 1)   # raw 0 in normalised space, per channel
r_, c_ = np.mgrid[0:H, 0:W]; dpx = np.minimum.reduce([r_, H - 1 - r_, c_, W - 1 - c_])      # integer distance to the nearest edge
off_px = int(np.ceil(a.inner_offset * H)); maxd = int(dpx.max())


def matched_inner_mask(nb, target):
    """Inner frame starting at off_px whose width is the smallest that covers >= target non-background pixels (nb: HxW bool)."""
    cnt = np.bincount(dpx[nb], minlength=maxd + 1)[off_px:]; cum = np.cumsum(cnt)
    w = int(min(np.searchsorted(cum, target) + 1, len(cum)))
    return (dpx >= off_px) & (dpx < off_px + w)


table = mri.build_table(a.project_root, a.processed_root)
rows = {}; t0 = time.time()
for fold in [int(f) for f in a.folds.split(",")]:
    held = mri.heldout_table(table, a.weights_root, fold)
    if a.limit: held = held.head(a.limit)
    net = mri.load_resnet34(a.weights_root, fold, dev); pf = mri.make_predict_fn(net, dev)
    raw = [mri.load_triplet(p) for p in held["Local_NPY_Path"]]
    X = np.stack([mri.normalise(r) for r in raw]); y = held.Label.values.astype(int)
    def occ(X, mask, fill):
        Z = X.copy(); Z[:, :, mask] = fill; return Z      # fill: scalar or (3,1)
    variants = {"none": X, "outer_grey": occ(X, m_out, 0.0), "inner_grey": occ(X, m_in, 0.0), "outer_black": occ(X, m_out, blackc),
                "inner_black": occ(X, m_in, blackc)}
    NB = [(r > a.bg_thresh).any(0) for r in raw]
    tgt = np.array([(nb & m_out).sum() for nb in NB]); MM = [matched_inner_mask(nb, t) for nb, t in zip(NB, tgt)]
    got = np.array([(nb & m).sum() for nb, m in zip(NB, MM)]); wid = np.array([m.sum() for m in MM])
    for nm, fill in (("grey", 0.0), ("black", blackc)):
        Z = X.copy()
        for i, m in enumerate(MM): Z[i][:, m] = fill
        variants["innermatch_" + nm] = Z
    P = {k: pf(v) for k, v in variants.items()}
    r = {"p_" + k: v[np.arange(len(y)), y] for k, v in P.items()}
    r.update({"pred_" + k: v.argmax(1) for k, v in P.items()})
    bg = lambda m: np.array([(x[:, m] <= a.bg_thresh).mean() for x in raw])
    r["outer_bg_frac"] = bg(m_out); r["inner_bg_frac"] = bg(m_in)
    r["target_nonbg"] = tgt; r["matched_nonbg"] = got; r["matched_area"] = wid
    r.update(y=y, fold=np.full(len(y), fold), ptid=held["PTID"].values.astype(str))
    for k, v in r.items(): rows.setdefault(k, []).append(v)
    np.savez_compressed(os.path.join(a.out, f"occ_fold{fold}.npz"), **r)
    print(f"fold {fold}: {len(y)} scans, acc {np.mean(r['pred_none'] == y):.3f}  ({time.time()-t0:.0f}s)", flush=True)
    del net
R = {k: np.concatenate(v) for k, v in rows.items()}
y, pt, fo = R["y"], R["ptid"], R["fold"]
print(f"\n{len(y)} scans, {len(set(pt))} subjects. share of each frame that is background (raw <= {a.bg_thresh}): outer {R['outer_bg_frac'].mean():.3f}, inner {R['inner_bg_frac'].mean():.3f}")
ok = R["target_nonbg"] > 0
print(f"content-matched inner frame: non-background pixels outer {R['target_nonbg'].mean():.0f} (mean), matched inner {R['matched_nonbg'].mean():.0f}; "
      f"mean ratio matched/target {np.mean(R['matched_nonbg'][ok] / R['target_nonbg'][ok]):.3f}; inner frame area {R['matched_area'].mean():.0f} px "
      f"(outer frame {m_out.sum()} px); scans with target < 50 non-bg pixels: {(R['target_nonbg'] < 50).sum()}")
tg, mt = R["target_nonbg"], R["matched_nonbg"]; wellm = (tg > 0) & (mt >= 0.75 * tg) & (mt <= 1.25 * tg)
print(f"scans where the matched inner frame is within +-25% of the outer frame's non-background pixel count: {wellm.sum()} of {len(y)}")
print("\ndrop in true-class probability when the frame is blanked (subject-clustered 95% CI)")
print("| fill | scope | n scans | drop, outer frame | drop, inner frame | outer minus inner [95% CI] | prediction changes, outer | prediction changes, inner |\n|---|---|---|---|---|---|---|---|")
scopes = [("all folds", np.ones(len(y), bool)), ("well matched (+-25%)", wellm)] + [(f"fold {f}", fo == f) for f in sorted(set(fo))] + [(f"class {c}", y == c) for c in range(3)]
for fill in ("grey", "black"):
    for inner_key, lab in ((f"inner_{fill}", f"{fill}, same area"), (f"innermatch_{fill}", f"{fill}, content-matched")):
        do_all = R["p_none"] - R[f"p_outer_{fill}"]; di_all = R["p_none"] - R["p_" + inner_key]
        ch_o = (R["pred_none"] != R[f"pred_outer_{fill}"]).astype(float); ch_i = (R["pred_none"] != R["pred_" + inner_key]).astype(float)
        for name, sel in scopes:
            d = do_all[sel] - di_all[sel]; ci = St.cluster_boot_ci(d, pt[sel])
            print(f"| {lab} | {name} | {sel.sum()} | {do_all[sel].mean():+.4f} | {di_all[sel].mean():+.4f} | {ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}] | {ch_o[sel].mean():.3f} | {ch_i[sel].mean():.3f} |")
