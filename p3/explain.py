"""Three attribution methods for the DINOv2 classifier. All return HxW float32 maps (higher = more evidence for `target`)."""
import numpy as np
import torch
import torch.nn.functional as F

PATCH = 14


def _grid(x):
    return x.shape[-2] // PATCH, x.shape[-1] // PATCH


def gradcam(net, x, target, relu=True):
    """Grad-CAM on the final patch tokens: channel weights = token-averaged gradient of the target logit,
    cam = ReLU(sum_d w_d * A_nd). x: 1x3xHxW tensor on device."""
    net.eval()
    x = x.clone().requires_grad_(False)
    with torch.enable_grad():
        h = net.backbone(pixel_values=x).last_hidden_state
        h.retain_grad()
        logits = net.head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))
        net.zero_grad(set_to_none=True)
        logits[0, target].backward()
    a, g = h[0, 1:].detach(), h.grad[0, 1:]
    cam = (a * g.mean(0, keepdim=True)).sum(-1)
    if relu: cam = F.relu(cam)
    gh, gw = _grid(x)
    cam = cam.reshape(1, 1, gh, gw)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return cam.cpu().numpy().astype(np.float32)


def token_gradact(net, x, target):
    """Per-token gradient x activation on the final patch tokens: map_n = ReLU(sum_d g_nd * A_nd). Unlike gradcam() it does not
    average the gradient over tokens, so each token keeps its own gradient. x: 1x3xHxW tensor on device."""
    net.eval()
    x = x.clone().requires_grad_(False)
    with torch.enable_grad():
        h = net.backbone(pixel_values=x).last_hidden_state
        h.retain_grad()
        logits = net.head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))
        net.zero_grad(set_to_none=True)
        logits[0, target].backward()
    a, g = h[0, 1:].detach(), h.grad[0, 1:]
    cam = F.relu((a * g).sum(-1))
    gh, gw = _grid(x)
    cam = cam.reshape(1, 1, gh, gw)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return cam.cpu().numpy().astype(np.float32)


def layer_gradact(net, x, target, layer=-2):
    """Gradient x activation on the patch tokens of an earlier hidden state (hidden_states[layer]; -2 = input of the last block).
    Here the gradient reaches each patch through the backbone's attention, so it differs per token (unlike gradcam()/token_gradact(),
    where the linear head gives every patch token the same gradient). map_n = ReLU(sum_d g_nd * A_nd). x: 1x3xHxW tensor on device."""
    net.eval()
    x = x.clone().requires_grad_(False)
    with torch.enable_grad():
        out = net.backbone(pixel_values=x, output_hidden_states=True)
        h = out.last_hidden_state; hs = out.hidden_states[layer]
        hs.retain_grad()
        logits = net.head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))
        net.zero_grad(set_to_none=True)
        logits[0, target].backward()
    a, g = hs[0, 1:].detach(), hs.grad[0, 1:]
    cam = F.relu((a * g).sum(-1))
    gh, gw = _grid(x)
    cam = cam.reshape(1, 1, gh, gw)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return cam.cpu().numpy().astype(np.float32)


def layer_maps(net, x, target):
    """Gradient x activation maps for EVERY transformer layer in one forward/backward pass. Returns {k: HxW map} for k = 1..12 where k indexes
    hidden_states[-k] (k=1: output of the last block, k=2: its input, ...). layer_gradact(net, x, target, -k) gives the same map as layer_maps(...)[k]."""
    net.eval()
    x = x.clone().requires_grad_(False)
    with torch.enable_grad():
        out = net.backbone(pixel_values=x, output_hidden_states=True)
        h = out.last_hidden_state; hss = list(out.hidden_states)
        for t in hss: t.retain_grad()
        logits = net.head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))
        net.zero_grad(set_to_none=True)
        logits[0, target].backward()
    gh, gw = _grid(x); maps = {}
    for k in range(1, len(hss)):                      # skip the embedding output (hss[0])
        t = hss[-k]; a, g = t[0, 1:].detach(), t.grad[0, 1:]
        cam = F.relu((a * g).sum(-1)).reshape(1, 1, gh, gw)
        maps[k] = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy().astype(np.float32)
    return maps


@torch.no_grad()
def rollout(net_eager, x):
    """Attention rollout (Abnar & Zuidema 2020), CLS->patch row. Needs a model built with eager=True.
    Class-agnostic by construction: it does not depend on the target."""
    out = net_eager.backbone(pixel_values=x, output_attentions=True)
    T = out.attentions[0].shape[-1]
    R = torch.eye(T, device=x.device)
    for A in out.attentions:
        a = A[0].mean(0) + torch.eye(T, device=x.device)
        a = a / a.sum(-1, keepdim=True)
        R = a @ R
    m = R[0, 1:]
    gh, gw = _grid(x)
    m = m.reshape(1, 1, gh, gw)
    m = F.interpolate(m, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return m.cpu().numpy().astype(np.float32)


def shap_superpixel(predict_fn, x_np, target, g=8, n_perm=16, baseline="blur", seed=0):
    """Monte-Carlo permutation Shapley values over a g x g grid of superpixels (model-agnostic).
    Cost: n_perm * (g*g + 1) forward passes. x_np: 3xHxW. Returns HxW map."""
    from .metrics import make_baseline, upsample_cells
    rng = np.random.RandomState(seed)
    b = make_baseline(x_np, baseline, seed)
    H, W = x_np.shape[1:]
    n = g * g
    phi = np.zeros(n)
    for _ in range(n_perm):
        perm = rng.permutation(n)
        masks = np.zeros((n + 1, n), bool)
        for k in range(1, n + 1):
            masks[k:, perm[k - 1]] = True
        xs = np.stack([np.where(upsample_cells(m.reshape(g, g), H, W)[None], x_np, b) for m in masks])
        p = predict_fn(xs)[:, target]
        d = np.diff(p)                    # marginal contribution of the k-th added cell
        phi[perm] += d
    phi /= n_perm
    return upsample_cells(phi.reshape(g, g), H, W).astype(np.float32)
