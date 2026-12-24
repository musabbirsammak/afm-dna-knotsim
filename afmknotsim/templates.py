from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from .geometry import hermite_path, polyline_length


class TemplateError(RuntimeError):
    pass


def twist_region(
    n,
    rng,
    pitch_median=10.0,
    pitch_sigma=0.45,
    pitch_jitter=0.3,
    angle_range=(55.0, 115.0),
    asym_range=(0.55, 1.0),
    pitch_scale=1.0,
    dx=0.1,
):
    """Two interwound strands along the x axis that cross each other n times.

    S1 follows y = +a1 cos(phi(x)) and S2 follows y = -a2 cos(phi(x)), for x
    from 0 to W. The strands cross where cos(phi) = 0. The phase phi is a
    PCHIP curve through phi(x_k) = k*pi, where x_0 = 0 and x_k is the sum of
    the first k spacings. So phi rises from 0 to n*pi and never decreases,
    which gives exactly n crossings, one between each pair of consecutive
    x_k. All lengths are in nm.

    Parameters
    ----------
    n : int
        Number of crossings, at least 1.
    rng : numpy.random.Generator
        Source of all random draws.
    pitch_median : float
        Median spacing between consecutive x_k over many molecules.
    pitch_sigma : float
        Log-normal spread of the typical spacing from molecule to molecule.
    pitch_jitter : float
        Log-normal spread of the individual spacings around that typical
        value within one region. Every spacing is clipped to [2.5, 80].
    angle_range : (float, float)
        Range in degrees for the crossing angle. One angle is drawn per region
        and, together with the mean spacing, sets the larger amplitude
        (minimum 1.2).
    asym_range : (float, float)
        The smaller amplitude is this fraction of the larger one. A coin flip
        decides which strand gets the smaller amplitude.
    pitch_scale : float
        Multiplies ``pitch_median``. Templates lower it to make a region
        shorter when a closing arc cannot fit.
    dx : float
        Step in x between sample points. The point x = W is always included.

    Returns
    -------
    dict with keys
        ``S1``, ``S2`` : (m, 2) arrays of (x, y) points, open curves sampled
            at the same x values. S1 starts at (0, +a1) (top-left), S2 at
            (0, -a2) (bottom-left). Both are horizontal at x = 0 and x = W.
        ``W`` : length of the region along x (the sum of the spacings).
        ``a1``, ``a2`` : amplitudes of S1 and S2.
        ``spacings`` : the n clipped spacings between consecutive x_k. These
            are not the distances between crossings. Each crossing lies
            between two x_k, so measure crossing distances on the curves.
        ``y1_right``, ``y2_right`` : y of S1 and S2 at x = W. For odd ``n``
            the strands have swapped sides (S1 ends at -a1); for even ``n``
            they end on the side where they started.

    Raises
    ------
    TemplateError
        If ``n`` is 0.
    """
    if n == 0:
        raise TemplateError("twist region needs n >= 1")
    base = pitch_scale * pitch_median * np.exp(pitch_sigma * rng.standard_normal())
    sp = base * np.exp(pitch_jitter * rng.standard_normal(n))
    sp = np.clip(sp, 2.5, 80.0)
    xk = np.concatenate([[0.0], np.cumsum(sp)])
    W = float(xk[-1])
    phi = PchipInterpolator(xk, np.pi * np.arange(n + 1))
    theta = np.deg2rad(rng.uniform(*angle_range))
    a1 = max(1.2, float(np.mean(sp)) * np.tan(theta / 2) / np.pi)
    a2 = a1 * rng.uniform(*asym_range)
    if rng.random() < 0.5:
        a1, a2 = a2, a1
    x = np.arange(0.0, W + 1e-9, dx)
    if x[-1] < W:
        x = np.append(x, W)
    c = np.cos(phi(x))
    S1 = np.column_stack([x, a1 * c])
    S2 = np.column_stack([x, -a2 * c])
    return dict(
        S1=S1,
        S2=S2,
        W=W,
        a1=a1,
        a2=a2,
        spacings=sp,
        y1_right=float(S1[-1, 1]),
        y2_right=float(S2[-1, 1]),
    )


def _bisect_scale(build, target, lo, hi, iters=40):
    """Find s in [lo, hi] with polyline_length(build(s)) ~= target."""
    f_lo = polyline_length(build(lo), closed=False)
    if f_lo > target:
        raise TemplateError(f"target arc length {target:.1f} below minimum {f_lo:.1f}")
    while polyline_length(build(hi), closed=False) < target:
        hi *= 2
        if hi > 1e5:
            raise TemplateError("arc length bisection diverged")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if polyline_length(build(mid), closed=False) < target:
            lo = mid
        else:
            hi = mid
    return build(0.5 * (lo + hi))


def outer_arc(p_right, p_left, side, W, a_max, target, rng):
    """Arc from right strand end (heading +x) around one side to left end (arriving +x)."""
    asp = rng.uniform(0.6, 1.6)          # height / half-width aspect
    skew = rng.uniform(-0.25, 0.25)      # apex shifted left/right
    rr = rng.uniform(0.7, 1.3)           # right vs left bulge
    yR, yL = p_right[1], p_left[1]

    def build(s):
        H = a_max + 3.0 + s * asp
        R1 = 2.0 + s * 0.5 * rr
        R2 = 2.0 + s * 0.5 / rr
        apex_x = W / 2 + skew * (W + s)
        pts = [p_right, (W + R1, yR + side * 0.5 * (H - side * yR)),
               (apex_x, side * H), (-R2, yL + side * 0.5 * (H - side * yL)), p_left]
        tan = [(1, 0), (0, side), (-1, 0), (0, -side), (1, 0)]
        return hermite_path(pts, tan, n_per_seg=200)

    return _bisect_scale(build, target, 0.0, 200.0)


def end_bulb(p_top, p_bot, end, a_max, target, rng):
    """Loop joining the two strand ends at one end of the region.

    end = -1 for the left end (bulb extends to -x), +1 for the right end.
    Returns curve from p_top to p_bot.
    """
    asp = rng.uniform(0.5, 1.5)

    def build(s):
        Lx = 3.0 + s
        B = 1.0 + s * 0.5 * asp
        x0 = p_top[0]
        pts = [p_top, (x0 + end * Lx / 2, p_top[1] + B), (x0 + end * Lx, 0.5 * (p_top[1] + p_bot[1])),
               (x0 + end * Lx / 2, p_bot[1] - B), p_bot]
        tan = [(end, 0), (end, 0), (0, -1), (-end, 0), (-end, 0)]
        return hermite_path(pts, tan, n_per_seg=200)

    return _bisect_scale(build, target, 0.0, 400.0)


def clasp_arc(p_top, p_bot, W, bulb_top, bulb_bot, bulb_xmin, target, rng):
    """Closing arc of a twist knot: from the right strand ends, around the top,
    down through the left end bulb (2 clasp crossings), around the bottom, back."""
    u = rng.uniform(0.35, 0.65)
    xd = bulb_xmin * u                     # descent line inside the bulb
    asp_t, asp_b = rng.uniform(0.6, 1.4, size=2)

    def build(s):
        Yt = bulb_top + 4.0 + s * asp_t
        Yb = bulb_bot - 4.0 - s * asp_b
        R = 3.0 + 0.4 * s
        Rc = 0.5 * (Yt - bulb_top)
        pts = [p_top, (W + R, 0.5 * (p_top[1] + Yt)), (0.5 * (W + xd), Yt),
               (xd, Yt - Rc), (xd, Yb + 0.5 * (bulb_bot - Yb)), (0.5 * (W + xd), Yb),
               (W + R, 0.5 * (p_bot[1] + Yb)), p_bot]
        tan = [(1, 0), (0, 1), (-1, 0), (0, -1), (0, -1), (1, 0), (0, 1), (-1, 0)]
        return hermite_path(pts, tan, n_per_seg=200)

    return _bisect_scale(build, target, 0.0, 400.0)


def assemble(pieces, tol=1e-6):
    """Chain open pieces into closed components by matching end points."""
    pieces = [np.asarray(p, float) for p in pieces]
    used = [False] * len(pieces)
    comps = []
    while not all(used):
        i = used.index(False)
        used[i] = True
        chain = [pieces[i]]
        start = pieces[i][0]
        end = pieces[i][-1]
        while np.linalg.norm(end - start) > tol:
            found = False
            for j, p in enumerate(pieces):
                if used[j]:
                    continue
                if np.linalg.norm(p[0] - end) < tol:
                    chain.append(p[1:]); end = p[-1]
                elif np.linalg.norm(p[-1] - end) < tol:
                    chain.append(p[::-1][1:]); end = p[0]
                else:
                    continue
                used[j] = True
                found = True
                break
            if not found:
                raise TemplateError("pieces do not close")
        C = np.vstack(chain)[:-1]
        comps.append(C)
    return comps


def circle(lengths, rng, **_):
    L = lengths[0]
    t = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    ecc = rng.uniform(0.6, 1.0)
    r = L / (2 * np.pi)
    P = np.column_stack([r * np.cos(t), r * ecc * np.sin(t)])
    P *= L / polyline_length(P)
    return [P], 0


def torus2(lengths, rng, n, pitch_median=10.0, pitch_sigma=0.45, **_):
    """T(2, n): twist region closed by an arc above and an arc below.

    n odd -> knot (lengths = [L]); n even -> 2-component link (lengths = [L1, L2],
    L1 = top-arc component, L2 = bottom-arc component).
    """
    scale = 1.0
    for _attempt in range(25):
        tr = twist_region(n, rng, pitch_median, pitch_sigma, pitch_scale=scale)
        S1, S2 = tr["S1"], tr["S2"]
        amax = max(tr["a1"], tr["a2"])
        top_r, bot_r = (S1[-1], S2[-1]) if S1[-1, 1] > S2[-1, 1] else (S2[-1], S1[-1])
        lS1, lS2 = polyline_length(S1, False), polyline_length(S2, False)
        if n % 2 == 1:
            rest = lengths[0] - lS1 - lS2
            f = rng.uniform(0.3, 0.7)
            t_top, t_bot = f * rest, (1 - f) * rest
        else:
            # top arc closes S1 (S1 ends top-right for even n), bottom closes S2
            t_top, t_bot = lengths[0] - lS1, lengths[1] - lS2
        try:
            top = outer_arc(top_r, S1[0], +1, tr["W"], amax, t_top, rng)
            bot = outer_arc(bot_r, S2[0], -1, tr["W"], amax, t_bot, rng)
        except TemplateError:
            scale *= 0.85
            continue
        comps = assemble([S1, S2, top, bot])
        if n % 2 == 0:
            # order components as [top-arc component, bottom-arc component]
            comps.sort(key=lambda C: -C[:, 1].max())
        return comps, n
    raise TemplateError("torus template infeasible for requested lengths")


def twist_knot(lengths, rng, k, pitch_median=10.0, pitch_sigma=0.45, **_):
    """Twist knot with k half-twists and a clasp (k+2 crossings)."""
    L = lengths[0]
    for _attempt in range(25):
        tr = twist_region(k, rng, pitch_median, pitch_sigma)
        S1, S2 = tr["S1"], tr["S2"]
        amax = max(tr["a1"], tr["a2"])
        lS = polyline_length(S1, False) + polyline_length(S2, False)
        rest = L - lS
        fb = rng.uniform(0.25, 0.45)
        try:
            bulb = end_bulb(S1[0], S2[0], -1, amax, fb * rest, rng)
        except TemplateError:
            continue
        top_r, bot_r = (S1[-1], S2[-1]) if S1[-1, 1] > S2[-1, 1] else (S2[-1], S1[-1])
        btop, bbot, bxmin = bulb[:, 1].max(), bulb[:, 1].min(), bulb[:, 0].min()
        try:
            arc = clasp_arc(top_r, bot_r, tr["W"], btop, bbot, bxmin, rest - polyline_length(bulb, False), rng)
        except TemplateError:
            continue
        return assemble([S1, S2, bulb, arc]), k + 2
    raise TemplateError("twist-knot template infeasible")


def plectoneme(lengths, rng, n, pitch_median=10.0, pitch_sigma=0.45, **_):
    """Supercoiled unknot: twist region with an end loop at each end."""
    L = lengths[0]
    for _attempt in range(25):
        tr = twist_region(n, rng, pitch_median * 1.5, pitch_sigma)
        S1, S2 = tr["S1"], tr["S2"]
        amax = max(tr["a1"], tr["a2"])
        rest = L - polyline_length(S1, False) - polyline_length(S2, False)
        f = rng.uniform(0.3, 0.7)
        top_r, bot_r = (S1[-1], S2[-1]) if S1[-1, 1] > S2[-1, 1] else (S2[-1], S1[-1])
        try:
            left = end_bulb(S1[0], S2[0], -1, amax, f * rest, rng)
            right = end_bulb(top_r, bot_r, +1, amax, (1 - f) * rest, rng)
        except TemplateError:
            continue
        return assemble([S1, S2, left, right]), n
    raise TemplateError("plectoneme template infeasible")


TEMPLATES = {"circle": circle, "torus2": torus2, "twist_knot": twist_knot, "plectoneme": plectoneme}
