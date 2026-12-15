"""Numpy-only helpers for the SHAP self-noise experiment (E4b)."""
import itertools
import numpy as np
from . import metrics as M


def pair_stats(maps):
    """maps: K x H x W maps of ONE image/model from K permutation seeds.
    Returns mean Spearman rank corr and mean top-20% IoU over all K*(K-1)/2 pairs."""
    pairs = list(itertools.combinations(range(len(maps)), 2))
    rc = np.mean([M.rank_corr(maps[i], maps[j]) for i, j in pairs])
    iou = np.mean([M.topk_iou(maps[i], maps[j]) for i, j in pairs])
    return float(rc), float(iou)


def convergence(maps_lo, maps_hi):
    """Agreement of low-budget maps (K_lo) with the mean of high-budget maps (rank corr, top-20% IoU), averaged over K_lo."""
    ref = np.mean(maps_hi, 0)
    rc = np.mean([M.rank_corr(m, ref) for m in maps_lo]); iou = np.mean([M.topk_iou(m, ref) for m in maps_lo])
    return float(rc), float(iou)
