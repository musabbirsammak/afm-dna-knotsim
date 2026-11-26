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
