"""Edge-reliance probe (E5, detector-free): blank the outer frame vs an equal-area inner frame and compare the
drop in the model's probability of the true class. numpy only."""
import numpy as np


def ring_mask(H, W, offset, width):
    """Square-ring mask: pixels whose distance to the nearest image edge lies in [offset, offset+width) (fractions of H)."""
    r, c = np.mgrid[0:H, 0:W]
    d = np.minimum.reduce([r, H - 1 - r, c, W - 1 - c]) / H
    return (d >= offset) & (d < offset + width)


def matched_inner_ring(H, W, outer_width, inner_offset):
    """Inner ring starting at inner_offset whose area is closest to the outer ring's (searched over whole-pixel widths)."""
    target = ring_mask(H, W, 0.0, outer_width).mean()
    best, best_err = None, 1e9
    for w_px in range(1, H // 2):
        m = ring_mask(H, W, inner_offset, w_px / H)
        err = abs(m.mean() - target)
        if err < best_err:
            best, best_err = m, err
    return best


def occlude(x, mask, fill=0.0):
    """x: CxHxW normalised; fill=0 is dataset-mean grey."""
    y = x.copy(); y[:, mask] = fill
    return y
