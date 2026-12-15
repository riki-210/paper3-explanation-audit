"""Bootstrap CIs over images and Holm-corrected paired comparisons. Pure numpy."""
import numpy as np


def boot_ci(x, n_boot=5000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), (n_boot, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def paired_boot_p(a, b, n_boot=5000, seed=0):
    """Two-sided bootstrap p for mean(a-b)=0, resampling images (paired). Returns (mean diff, p)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), (n_boot, len(d)))
    m = d[idx].mean(1)
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return float(d.mean()), float(max(p, 1.0 / n_boot))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, same order as input."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def _cluster_idx(clusters):
    u, inv = np.unique(np.asarray(clusters), return_inverse=True)
    return len(u), inv


def cluster_boot_ci(x, clusters, n_boot=5000, alpha=0.05, seed=0):
    """Bootstrap over clusters (patients/subjects): resample clusters with replacement, mean over all their images."""
    x = np.asarray(x, float); k, inv = _cluster_idx(clusters)
    sums = np.bincount(inv, weights=x, minlength=k); cnt = np.bincount(inv, minlength=k).astype(float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, k, (n_boot, k))
    m = sums[idx].sum(1) / cnt[idx].sum(1)
    return float(x.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def cluster_paired_boot_p(a, b, clusters, n_boot=5000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float); k, inv = _cluster_idx(clusters)
    sums = np.bincount(inv, weights=d, minlength=k); cnt = np.bincount(inv, minlength=k).astype(float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, k, (n_boot, k))
    m = sums[idx].sum(1) / cnt[idx].sum(1)
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return float(d.mean()), float(max(p, 1.0 / n_boot))
