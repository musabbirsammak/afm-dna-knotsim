"""Curve utilities: Hermite paths, arc-length resampling, segment intersections."""

from __future__ import annotations

import numpy as np
import scipy
from scipy.spatial import cKDTree


def hermite_path(points, tangents, n_per_seg=60, tangent_scale=1.0):
    """Draws a smooth curve through a list of points, heading in a chosen
    direction at each point.

    Between each pair of neighbouring points it builds one cubic segment
    that starts at the first point, ends at the second, leaves in the first
    point's direction and arrives in the second point's direction. The
    segments are chained, so the curve has no corners at the points.

    Only the direction of each tangent is used; its length is ignored. The
    speed at each end of a segment is set to the distance between its two
    points, multiplied by tangent_scale. With tangent_scale = 1 the turns come
    out close to circular arcs.

    Args:
        points (array-like): (K, 2) list of K points the curve must pass
                             through, in order.
        tangents (array-like): (K, 2) direction the curve heads at each point,
                               e.g. (1, 0) for right, (0, 1) for up. Any
                               length is fine.
        n_per_seg (int, optional): Number of points drawn per segment.
                                   Defaults to 60.
        tangent_scale (float, optional): Multiplies the speed at each end of a
                                         segment. Below 1 gives tighter turns
                                         near the points, above 1 gives wider
                                         bulges. Defaults to 1.0.

    Returns:
        ndarray: ((K − 1) × n_per_seg + 1, 2) array of curve points, from the
                 first point to the last, both included.
    """
    P = np.asarray(points, float)
    T = np.asarray(tangents, float)
    # safeguard so that an input like (1, 1) or (2, 0) still gives speed
    # exactly L, rather than sqrt of 2 or 2L, etc.
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    out = []
    # u is the how far along this segment number, from 0
    # at the segment's start point to 1 at its end point;
    # makes n_per_seg evenly spaced values of u from 0
    # up to but not including 1
    u = np.linspace(0.0, 1.0, n_per_seg, endpoint=False)

    # the 4 weights of hermite path
    h00 = 2 * u**3 - 3 * u**2 + 1
    h10 = u**3 - 2 * u**2 + u
    h01 = -2 * u**3 + 3 * u**2
    h11 = u**3 - u**2

    for i in range(len(P) - 1):
        p0, p1 = P[i], P[i + 1]
        # speed
        L = np.linalg.norm(p1 - p0) * tangent_scale
        m0, m1 = T[i] * L, T[i + 1] * L
        seg = (
            h00[:, None] * p0
            + h10[:, None] * m0
            + h01[:, None] * p1
            + h11[:, None] * m1
        )
        out.append(seg)
    out.append(P[-1][None, :])
    return np.vstack(out)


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
        np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0), axis=1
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


def tangents_closed(P):
    """Return directions of DNA at each point"""
    d = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


def smooth_closed(P, sigma_pts):
    """Gaussian smoothing of a closed polyline (sigma in vertices)."""
    if sigma_pts <= 0:
        return P.copy()
    from scipy.ndimage import gaussian_filter1d

    return np.column_stack(
        [gaussian_filter1d(P[:, k], sigma_pts, mode="wrap") for k in range(P.shape[1])]
    )


def segment_intersections(components, exclude_adjacent=2):
    """All proper intersections between segments of closed polylines.

    components : list of (N_c, 2) arrays (closed curves; last vertex joins first)
    Returns a list of dicts with keys
        ca, ia, ta  - component, segment index, fraction along segment for strand A
        cb, ib, tb  - same for strand B
        p           - intersection point (2,)
    """
    segs_a, segs_b, comp, idx = [], [], [], []
    for c, P in enumerate(components):
        Q = np.roll(P, -1, axis=0)
        segs_a.append(P)
        segs_b.append(Q)
        comp.append(np.full(len(P), c))
        idx.append(np.arange(len(P)))

    A = np.vstack(segs_a)
    B = np.vstack(segs_b)
    comp = np.concatenate(comp)
    idx = np.concatenate(idx)
    nseg = np.array([len(P) for P in components])

    mid = 0.5 * (A + B)
    seglen = np.linalg.norm(B - A, axis=1)
    r = float(seglen.max()) * 1.01 + 1e-9

    tree = cKDTree(mid)
    pairs = tree.query_pairs(r, output_type="ndarray")

    if len(pairs) == 0:
        return []

    i, j = pairs[:, 0], pairs[:, 1]
    same = comp[i] == comp[j]
    n_c = nseg[comp[i]]
    di = np.abs(idx[i] - idx[j])
    di = np.minimum(di, n_c - di)
    ok = ~(same & (di <= exclude_adjacent))  # skip segments sharing/near a vertex
    i, j = i[ok], j[ok]

    p, r1 = A[i], B[i] - A[i]
    q, r2 = A[j], B[j] - A[j]
    den = r1[:, 0] * r2[:, 1] - r1[:, 1] * r2[:, 0]
    qp = q - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[:, 0] * r2[:, 1] - qp[:, 1] * r2[:, 0]) / den
        u = (qp[:, 0] * r1[:, 1] - qp[:, 1] * r1[:, 0]) / den

    hit = (np.abs(den) > 1e-12) & (t >= 0) & (t < 1) & (u >= 0) & (u < 1)
    out = []
    for k in np.nonzero(hit)[0]:
        out.append(
            dict(
                ca=int(comp[i[k]]),
                ia=int(idx[i[k]]),
                ta=float(t[k]),
                cb=int(comp[j[k]]),
                ib=int(idx[j[k]]),
                tb=float(u[k]),
                p=p[k] + t[k] * r1[k],
            )
        )
    return out
