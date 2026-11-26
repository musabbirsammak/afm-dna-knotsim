"""Curve utilities: Hermite paths, arc-length resampling, segment intersections."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def polyline_length(P, closed=True):
    """measures how long the DNA is. it adds up the straight-line distances 
    between each pair of neighbouring points, plus the gap from the last point 
    back to the first if the curve is a closed ring..

    Args:
        P (ndarray): (N,2) array of N DNA positions
        closed (bool, optional): Closed loop or open loop. Defaults to True.

    Returns:
        float: length of DNA
    """
    d = np.diff(P, axis=0)
    L = np.sum(np.linalg.norm(d, axis=1))
    if closed:
        L += np.linalg.norm(P[0] - P[-1])
    return float(L)


def cumulative_s(P, closed=True):
    """Compute arc length at each vertex starting at 0 and total length.

    Args:
        P (ndarray): (N,2) array of N DNA positions
        closed (bool, optional): Closed loop or open loop. Defaults to True.
    
    Returns:
        float, float: cumulative arc lengths at each vertex, length of DNA
    """
    seg = np.linalg.norm(
        np.diff(
            np.vstack([P, P[:1]]) if closed else P, 
            axis=0),
        axis=1
    )
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    return s[:-1] if closed else s, float(total)


def resample_closed(P, spacing, extra=None):
    """Resample a closed polyline at nearly uniform arc-length spacing.

    Args:
        P (ndarray): (N,2) array of N DNA positions
        spacing (float): how far apart, in nanometres, you want neighbouring 
                         points to be after resampling. For example, a 768.4 nm 
                         DNA ring with spacing=0.5 gets round(768.4 / 0.5) = 1537 
                         points, evenly spread, each about 0.5 nm from the next.
        extra: An optional (N,) or (N, k) array of per-vertex values that are
               linearly interpolated along with the coordinates (e.g. the 
               topology z-code).
    """
    P = np.asarray(P, float)
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-12])
    Q = Q[keep]
    s, total = cumulative_s(Q, closed=False)

    # a safety minimum so a curve never ends up with too 
    # few points to be a ring. For real DNA it is never used
    n = max(8, int(round(total / spacing)))
    
    snew = np.linspace(0.0, total, n, endpoint=False)
    x = np.interp(snew, s, Q[:, 0])
    y = np.interp(snew, s, Q[:, 1])
    R = np.column_stack([x, y])
    
    if extra is None:
        return R
    
    E = np.asarray(extra, float)
    E = np.concatenate([E, E[:1]], axis=0)[keep]
    if E.ndim == 1:
        return R, np.interp(snew, s, E)
    return R, np.column_stack([np.interp(snew, s, E[:, k]) for k in range(E.shape[1])])

