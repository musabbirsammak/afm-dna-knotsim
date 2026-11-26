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
