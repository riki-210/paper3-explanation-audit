"""Train the Paper-2 DINOv2-base classifier (same Net) on GRAZPEDWRI-DX image-level fracture_visible. Saves best_model.pt + summary.json
so p3.model.load_net() can load it. usage: python graz/train_graz_dino.py --model-dir ~/hf_cache/dinov2-base --out out/graz_dino_s1 --seed 1"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from graz_common import load_table, load_img
from p3 import model as Mdl

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/mediinsight_project/data/GRAZPEDWRI-DX"))
ap.add_argument("--index-csv", default=os.path.expanduser("~/mediinsight_project/data/graz_index.csv"))
ap.add_argument("--model-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--img-size", type=int, default=224)
ap.add_argument("--p1-epochs", type=int, default=5); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--patience", type=int, default=8)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--lr-ft", type=float, default=2e-5); ap.add_argument("--lr-head", type=float, default=2e-4); ap.add_argument("--lr-p1", type=float, default=1e-3)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S = a.img_size
assert S % 14 == 0


class DS(Dataset):
    def __init__(self, df, aug): self.p, self.y, self.aug = df["path"].values, df["label"].values, aug
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        x = load_img(self.p[i], S)
        if self.aug and np.random.rand() < 0.5: x = np.ascontiguousarray(x[:, :, ::-1])
        return torch.from_numpy(x), int(self.y[i])


tr, va, te = (load_table(a.root, a.index_csv, s) for s in ("train", "validation", "test"))
if a.limit: tr, va, te = tr.head(a.limit), va.head(a.limit), te.head(a.limit)
print({k: (len(d), float(d.label.mean())) for k, d in zip(("train", "val", "test"), (tr, va, te))}, flush=True)
mk = lambda d, aug, sh: DataLoader(DS(d, aug), batch_size=a.bs, shuffle=sh, num_workers=a.workers, pin_memory=True)
Ltr, Lva, Lte = mk(tr, True, True), mk(va, False, False), mk(te, False, False)
net = Mdl.Net(a.model_dir).to(dev)
@torch.no_grad()
def evaluate(L):
    net.eval(); P, Y = [], []
    for x, y in L:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            P.append(F.softmax(net(x.to(dev)).float(), 1)[:, 1].cpu().numpy())
        Y.append(y.numpy())
    P, Y = np.concatenate(P), np.concatenate(Y)
    from sklearn.metrics import roc_auc_score
    return float(((P > .5) == Y).mean()), float(roc_auc_score(Y, P)) if len(set(Y)) > 1 else float("nan")


best, t0, hist, bad = -1, time.time(), [], 0
def run_epoch(opt, ep_tag):
    net.train(); tot = 0
    for x, y in Ltr:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss = F.cross_entropy(net(x.to(dev)).float(), y.to(dev))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tot += loss.item()
    return tot / len(Ltr)


print("== phase 1: head only ==", flush=True)
for p in net.backbone.parameters(): p.requires_grad = False
opt1 = torch.optim.AdamW(net.head.parameters(), lr=a.lr_p1, weight_decay=0.05)
for ep in range(a.p1_epochs):
    l = run_epoch(opt1, "p1"); acc, auc = evaluate(Lva); print(f"p1 epoch {ep+1}/{a.p1_epochs} loss {l:.4f} val acc {acc:.4f} auc {auc:.4f} {time.time()-t0:.0f}s", flush=True)
    hist.append({"phase": 1, "epoch": ep + 1, "loss": l, "val_acc": acc, "val_auc": auc})
    if auc > best: best = auc; torch.save(net.state_dict(), os.path.join(a.out, "best_model.pt"))
print("== phase 2: full fine-tuning ==", flush=True)
for p in net.backbone.parameters(): p.requires_grad = True
opt2 = torch.optim.AdamW([{"params": net.backbone.parameters(), "lr": a.lr_ft}, {"params": net.head.parameters(), "lr": a.lr_head}], weight_decay=0.05)
warm = torch.optim.lr_scheduler.LambdaLR(opt2, lambda st: min(1.0, (st + 1) / 300.0))
for ep in range(a.epochs):
    net.train(); tot = 0
    for x, y in Ltr:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss = F.cross_entropy(net(x.to(dev)).float(), y.to(dev))
        opt2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt2.step(); warm.step(); tot += loss.item()
    l = tot / len(Ltr); acc, auc = evaluate(Lva); hist.append({"phase": 2, "epoch": ep + 1, "loss": l, "val_acc": acc, "val_auc": auc})
    print(f"p2 epoch {ep+1}/{a.epochs} loss {l:.4f} val acc {acc:.4f} auc {auc:.4f} {time.time()-t0:.0f}s", flush=True)
    if auc > best + 1e-4: best = auc; bad = 0; torch.save(net.state_dict(), os.path.join(a.out, "best_model.pt"))
    else:
        bad += 1
        if bad >= a.patience: print("early stopping (no val AUC gain for", a.patience, "epochs)"); break
net.load_state_dict(torch.load(os.path.join(a.out, "best_model.pt"), map_location=dev))
tacc, tauc = evaluate(Lte)
json.dump({"img_size": S, "dropout": 0.3, "seed": a.seed, "task": "GRAZPEDWRI-DX image-level fracture_visible", "best_val_auc": best,
           "test_acc": tacc, "test_auc": tauc, "history": hist}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print("TEST acc", tacc, "auc", tauc)
