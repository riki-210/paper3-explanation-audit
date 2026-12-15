"""E4: planted-shortcut benchmark. Fine-tune DINOv2 on one region with a corner marker correlated with the label
(rho = P(marker agrees with label)), then test (a) accuracy under congruent / flipped / no-marker conditions and
(b) whether each explanation method puts its mass on the marker (mass ratio > 1)."""
import argparse, json, os
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from p3 import data, model as Mdl, explain as X, metrics as M, shortcut as S

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", required=True); ap.add_argument("--index-csv", required=True)
ap.add_argument("--pooled-csv", required=True)          # data/partitions/pooled_index.csv (train/val)
ap.add_argument("--data-root", default=None); ap.add_argument("--region", required=True)
ap.add_argument("--rho", type=float, required=True); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--img-size", type=int, default=224); ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--n-expl", type=int, default=60); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
box = S.marker_box(a.img_size, a.img_size)

def train_marker(x, y, i): return S.add_marker(x, box) if S.has_marker(y, i, a.rho, a.seed) else x
tr = data.load_split(a.pooled_csv, a.region, "train", a.data_root, a.limit)
va = data.load_split(a.pooled_csv, a.region, "val", a.data_root, a.limit)
te = data.load_split(a.index_csv, a.region, "test", a.data_root, a.limit)
dl = DataLoader(data.XrDS(tr, a.img_size, True, train_marker), a.bs, shuffle=True, num_workers=a.workers, drop_last=True)
net = Mdl.Net(a.model_dir, 0.3, eager=True).to(dev)
opt = torch.optim.AdamW([{"params": net.backbone.parameters(), "lr": 2e-5}, {"params": net.head.parameters(), "lr": 2e-4}], weight_decay=0.05)
for ep in range(a.epochs):
    net.train(); tot = 0
    for x, y in dl:
        x, y = x.to(dev), y.to(dev)
        loss = F.cross_entropy(net(x), y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tot += float(loss)
    print(f"epoch {ep+1}/{a.epochs} loss {tot/len(dl):.4f}", flush=True)
net.eval(); pf = Mdl.make_predict_fn(net, dev)

def acc_under(df, cond):
    m = lambda x, y, i: S.add_marker(x, box) if S.condition_marker(y, cond) else x
    ys, ps = [], []
    for x, y in DataLoader(data.XrDS(df, a.img_size, False, m), 32, num_workers=a.workers):
        ps.append(pf(x.numpy()).argmax(1)); ys.append(y.numpy())
    return float((np.concatenate(ps) == np.concatenate(ys)).mean())
res = {"rho": a.rho, "seed": a.seed, "region": a.region, "box": box,
       "val_acc_train_dist": acc_under(va, "congruent") if a.rho > 0.5 else acc_under(va, "none"),
       "test_acc": {c: acc_under(te, c) for c in ("congruent", "flipped", "none")}}
res["shortcut_reliance"] = res["test_acc"]["congruent"] - res["test_acc"]["flipped"]
print(res, flush=True)

# does the explanation reveal the marker? use images WITH marker, target = predicted class
sub = data.stratified_sample(te, a.n_expl, a.seed)
mr = {"gradcam": [], "rollout": [], "shap": []}
empty = {"gradcam": [], "rollout": [], "shap": []}   # 1 if the map has no positive mass at all (mass ratio is then 0 by definition)
for _, r in sub.iterrows():
    x = S.add_marker(data.load_one(r["image_path"], a.img_size), box)
    xt = torch.from_numpy(x)[None].to(dev); tgt = int(pf(x[None])[0].argmax())
    maps = {"gradcam": X.gradcam(net, xt, tgt), "rollout": X.rollout(net, xt), "shap": X.shap_superpixel(pf, x, tgt, n_perm=8)}
    for k, amap in maps.items():
        mr[k].append(M.mass_ratio(amap, box)); empty[k].append(float(np.clip(amap, 0, None).sum() == 0))
res["marker_mass_ratio"] = {k: {"mean": float(np.mean(v)), "median": float(np.median(v)), "frac_gt2": float(np.mean(np.array(v) > 2))} for k, v in mr.items()}
res["empty_map_frac"] = {k: float(np.mean(v)) for k, v in empty.items()}
json.dump(res, open(os.path.join(a.out, f"planted_{a.region}_rho{a.rho}_s{a.seed}.json"), "w"), indent=1)
print(json.dumps(res["marker_mass_ratio"])); print("empty_map_frac", json.dumps(res["empty_map_frac"]))
