"""E4-MRI: planted-shortcut benchmark for the Paper 1 ResNet34 (3-class CN/EMCI/LMCI). MRI counterpart of run_planted.py.

A bright corner marker is correlated with the label "CN" with probability rho (rho=0.5: uninformative; 1.0: perfect).
ResNet34 (ImageNet init, Paper 1 recipe: class weights capped at 1.5x, no augmentation, one-cycle LR, final weights) is
fine-tuned on the TRAINING scans of one Paper 1 fold (everything not in that fold's held-out list, so participants are
disjoint). Held-out accuracy is measured with the marker congruent (iff CN), flipped (iff not CN) and absent; reliance =
acc(congruent) - acc(flipped).  Then Grad-CAM and superpixel SHAP are computed on held-out scans WITH the marker added, for the
predicted class, and the marker mass ratio is reported (>1: attribution concentrates on the marker).
Attention rollout does not apply (ResNet)."""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from p3 import mri, explain as X, metrics as M, shortcut as S

ap = argparse.ArgumentParser()
ap.add_argument("--project-root", required=True); ap.add_argument("--processed-root", required=True)
ap.add_argument("--weights-dir", required=True, help="only used for the fold's held-out id list")
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--rho", type=float, required=True); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--n-expl", type=int, default=60); ap.add_argument("--shap-perm", type=int, default=8)
ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--no-pretrained", action="store_true", help="testing only")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H, W = mri.IMG_SIZE
box = S.marker_box(H, W)


def cue(label): return int(label) == 0                      # the marker "means CN"
def has_marker(label, idx):
    agree = np.random.RandomState(a.seed * 1_000_003 + int(idx)).rand() < a.rho
    return cue(label) if agree else (not cue(label))
def cond_marker(label, cond): return {"congruent": cue(label), "flipped": not cue(label), "none": False}[cond]


class DS(Dataset):
    def __init__(self, df, train, marker_fn=None):
        self.df, self.train, self.marker_fn = df.reset_index(drop=True), train, marker_fn
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        v = np.load(r["Local_NPY_Path"]).astype(np.float32)
        s, e = mri.informative_range(v); span = e - s
        base = [s + int(round(span * p)) for p in (0.25, 0.5, 0.75)]
        if self.train:
            base = [int(np.clip(b + np.random.randint(-2, 3), s, e)) for b in base]
        x = mri.normalise(np.stack([v[j] for j in base], 0))
        if self.marker_fn is not None and self.marker_fn(int(r["Label"]), i):
            x = S.add_marker(x, box)
        return torch.from_numpy(x.astype(np.float32)), int(r["Label"])


table = mri.build_table(a.project_root, a.processed_root)
held = mri.heldout_table(table, a.weights_dir, a.fold)
train = table[~table["ImageID_Tag"].isin(set(held["ImageID_Tag"]))].reset_index(drop=True)
if a.limit: train, held = train.head(a.limit), held.head(a.limit)
print(f"fold {a.fold}: train {len(train)} scans, held-out {len(held)} scans, rho={a.rho}", flush=True)

import torchvision.models as tvm
net = tvm.resnet34(weights=None if a.no_pretrained else tvm.ResNet34_Weights.IMAGENET1K_V1)
net.fc = nn.Linear(net.fc.in_features, 3); net = net.to(dev)
cnt = np.bincount(train["Label"].values, minlength=3); w = cnt.sum() / (3 * cnt); w = np.minimum(w, w.min() * 1.5)
cw = torch.tensor(w, dtype=torch.float32, device=dev)
tl = DataLoader(DS(train, True, lambda y, i: has_marker(y, i)), a.bs, shuffle=True, num_workers=a.workers, drop_last=True)
head = [p for n, p in net.named_parameters() if n.startswith("fc")]
back = [p for n, p in net.named_parameters() if not n.startswith("fc")]
opt = torch.optim.Adam([{"params": back, "lr": 1e-5}, {"params": head, "lr": 1e-4}], betas=(0.9, 0.999))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-5, 1e-4], total_steps=a.epochs * len(tl))
scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
t0 = time.time()
for ep in range(a.epochs):
    net.train(); tot = 0
    for x, y in tl:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            loss = F.cross_entropy(net(x), y, weight=cw)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += float(loss)
    print(f"epoch {ep+1}/{a.epochs} loss {tot/len(tl):.4f} {time.time()-t0:.0f}s", flush=True)
net.eval(); pf = mri.make_predict_fn(net, dev)


def acc_under(cond):
    ys, ps = [], []
    for x, y in DataLoader(DS(held, False, lambda yy, i: cond_marker(yy, cond)), 64, num_workers=a.workers):
        ps.append(pf(x.numpy()).argmax(1)); ys.append(y.numpy())
    ys, ps = np.concatenate(ys), np.concatenate(ps)
    return float((ps == ys).mean()), {c: float((ps[ys == c] == c).mean()) for c in range(3)}


res = {"rho": a.rho, "seed": a.seed, "fold": a.fold, "box": box, "epochs": a.epochs, "n_train": len(train), "n_heldout": len(held)}
res["test_acc"], res["recall_by_class"] = {}, {}
for c in ("congruent", "flipped", "none"):
    res["test_acc"][c], res["recall_by_class"][c] = acc_under(c)
res["shortcut_reliance"] = res["test_acc"]["congruent"] - res["test_acc"]["flipped"]
print(res, flush=True)

sub = mri.stratified_per_class(held, max(1, a.n_expl // 3), seed=a.seed)
mr = {"gradcam": [], "shap": []}
for _, r in sub.iterrows():
    x = S.add_marker(mri.normalise(mri.load_triplet(r["Local_NPY_Path"])), box).astype(np.float32)
    xt = torch.from_numpy(x)[None].to(dev); tgt = int(pf(x[None])[0].argmax())
    mr["gradcam"].append(M.mass_ratio(mri.gradcam_resnet(net, xt, tgt), box))
    mr["shap"].append(M.mass_ratio(X.shap_superpixel(pf, x, tgt, g=8, n_perm=a.shap_perm), box))
res["marker_mass_ratio"] = {k: {"mean": float(np.mean(v)), "median": float(np.median(v)), "frac_gt2": float(np.mean(np.array(v) > 2))}
                            for k, v in mr.items()}
res["n_explained"] = len(sub)
json.dump(res, open(os.path.join(a.out, f"planted_MRI_fold{a.fold}_rho{a.rho}_s{a.seed}.json"), "w"), indent=1)
print(json.dumps(res["marker_mass_ratio"]))
