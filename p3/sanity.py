"""Adebayo-style model-randomisation sanity check, cascading from the head down to the embeddings."""
import copy
import numpy as np
import torch
import torch.nn as nn


def _reinit(module, backbone):
    for m in module.modules():
        if hasattr(backbone, "_init_weights"):
            backbone._init_weights(m)
        elif hasattr(m, "reset_parameters"):
            m.reset_parameters()


def randomised_variants(net, seed=0):
    """Yield (name, model) with progressively more of the network re-initialised:
    head -> head+top 3 blocks -> top 6 -> top 9 -> all blocks + embeddings."""
    layers = net.backbone.encoder.layer
    n = len(layers)
    plan = [("head", 0, False), ("head+top3", min(3, n), False), ("head+top6", min(6, n), False),
            ("head+top9", min(9, n), False), ("all", n, True)]
    for name, k, emb in plan:
        torch.manual_seed(seed)
        m = copy.deepcopy(net)
        _reinit(m.head, m.backbone)
        for i in range(n - k, n):
            _reinit(m.backbone.encoder.layer[i], m.backbone)
        if emb:
            _reinit(m.backbone.embeddings, m.backbone)
        yield name, m.eval()
