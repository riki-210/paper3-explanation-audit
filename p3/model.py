"""Paper 2 network, re-declared with identical parameter names so best_model.pt loads directly."""
import json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self, model_dir, dropout=0.3, eager=False):
        super().__init__()
        from transformers import AutoModel
        kw = {"attn_implementation": "eager"} if eager else {}
        self.backbone = AutoModel.from_pretrained(model_dir, **kw)
        d = self.backbone.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(dropout), nn.Linear(2 * d, 2))

    def features(self, x):
        h = self.backbone(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)

    def forward(self, x):
        return self.head(self.features(x))


def load_net(run_dir, model_dir, device, eager=False):
    """run_dir contains best_model.pt and summary.json from Paper 2's train_fm_dinov2.py."""
    meta = json.load(open(os.path.join(run_dir, "summary.json")))
    net = Net(model_dir, meta.get("dropout", 0.3), eager=eager)
    sd = torch.load(os.path.join(run_dir, "best_model.pt"), map_location="cpu")
    net.load_state_dict(sd, strict=True)
    return net.to(device).eval(), int(meta.get("img_size", 224))


def make_predict_fn(net, device, bs=64):
    """numpy [N,3,H,W] -> numpy probs [N,2]; fp32, no autocast, so explanations are not affected by bf16 noise."""
    @torch.no_grad()
    def f(xb):
        out = []
        for i in range(0, len(xb), bs):
            t = torch.from_numpy(np.ascontiguousarray(xb[i:i + bs])).to(device)
            out.append(F.softmax(net(t).float(), 1).cpu().numpy())
        return np.concatenate(out)
    return f
