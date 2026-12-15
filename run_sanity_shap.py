"""Model-randomisation check for superpixel SHAP (the check in run_explain.py / run_explain_mri.py covered Grad-CAM and rollout only).
Same protocol as before: first n_sanity images of the same deterministic sample, target = the trained model's predicted class, cascading re-initialisation
(X-ray: head, +top3, +top6, +top9, all; MRI: fc, +layer4, +layer4+3, +layer4-2, all), rank correlation with the STORED trained-model SHAP map from <maps>.
usage X-ray (fm): python run_sanity_shap.py --domain xr --run-dir $RES/tier2_XR_ELBOW_dinov2_base_s1 --model-dir ~/hf_cache/dinov2-base --index-csv ~/mediinsight_project/test_index.csv --region XR_ELBOW --maps out/XR_ELBOW_base/tier2_XR_ELBOW_dinov2_base_s1_maps.npz --out out/sanity_shap
usage MRI (adni): python run_sanity_shap.py --domain mri --project-root .../ADNI_Project --processed-root .../processed --weights-dir .../final --fold 1 --maps out/ADNI_mri/ResNet34_fold1_maps.npz --out out/sanity_shap
summary: python run_sanity_shap.py --summarise out/sanity_shap"""
import argparse, glob, json, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--summarise", default=None)
ap.add_argument("--domain", choices=["xr", "mri"]); ap.add_argument("--maps"); ap.add_argument("--out")
ap.add_argument("--n-sanity", type=int, default=30); ap.add_argument("--shap-perm", type=int, default=16)
ap.add_argument("--run-dir"); ap.add_argument("--model-dir"); ap.add_argument("--index-csv"); ap.add_argument("--region"); ap.add_argument("--data-root", default=None)
ap.add_argument("--project-root"); ap.add_argument("--processed-root"); ap.add_argument("--weights-dir"); ap.add_argument("--fold", type=int)
a = ap.parse_args()

if a.summarise:
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.summarise, "*.json")))]
    levels = list(R[0]["sanity"].keys()); print(f"{len(R)} runs")
    for dom in sorted({r["domain"] for r in R}):
        rr = [r for r in R if r["domain"] == dom]; print(f"\n{dom}: mean SHAP rank correlation with the trained-model map after re-initialisation (per-run values in brackets)")
        for l in levels:
            v = [r["sanity"][l]["shap"] for r in rr]; print(f"  {l}: mean {np.mean(v):.3f}  [{', '.join(f'{x:.2f}' for x in v)}]")
    sys.exit(0)

import torch
from p3 import explain as X, metrics as M
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); os.makedirs(a.out, exist_ok=True)
Z = np.load(a.maps); ref = Z["shap"][:a.n_sanity].astype(np.float32); pred = Z["pred"][:a.n_sanity]
if a.domain == "xr":
    from p3 import data, model as Mdl, sanity
    net, S = Mdl.load_net(a.run_dir, a.model_dir, dev, eager=True)
    df = data.stratified_sample(data.load_split(a.index_csv, a.region, "test", a.data_root, 0), 100).head(a.n_sanity)
    tag = os.path.basename(os.path.normpath(a.run_dir)); variants = sanity.randomised_variants(net)
    load = lambda r: data.load_one(r["image_path"], S); shap_kw = {}; mkpf = lambda m: Mdl.make_predict_fn(m, dev)
else:
    from p3 import mri
    table = mri.build_table(a.project_root, a.processed_root); held = mri.heldout_table(table, a.weights_dir, a.fold)
    df = mri.stratified_per_class(held, 30).head(a.n_sanity); net = mri.load_resnet34(a.weights_dir, a.fold, dev)
    tag = f"ResNet34_fold{a.fold}"; variants = mri.randomised_variants_resnet(net)
    load = lambda r: mri.normalise(mri.load_triplet(r["Local_NPY_Path"])); shap_kw = {"g": 8}; mkpf = lambda m: mri.make_predict_fn(m, dev)
assert len(df) == len(ref) == len(pred), (len(df), len(ref), len(pred))
X_ = [load(r) for _, r in df.iterrows()]; san = {}; t0 = time.time()
for name, rnet in variants:
    pf = mkpf(rnet); cs = []
    for j, x_np in enumerate(X_):
        m = X.shap_superpixel(pf, x_np, int(pred[j]), n_perm=a.shap_perm, **shap_kw); cs.append(M.rank_corr(m, ref[j]))
    san[name] = {"shap": float(np.mean(cs))}; print("  sanity", name, san[name], f"{time.time()-t0:.0f}s", flush=True); del rnet
json.dump({"tag": tag, "domain": a.domain, "n": len(df), "sanity": san}, open(os.path.join(a.out, tag + ".json"), "w")); print("done", tag)
