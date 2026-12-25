"""Crossings, over/under assignment and knot invariants.

Topology bookkeeping uses a per-vertex code ``z`` carried along each curve:
near a crossing the over strand has z > 0 and the under strand z < 0, and a
pushed loop lying on top of everything gets a large z. Physical heights for
rendering are computed separately from the crossing list (see ``render``).
"""

from __future__ import annotations

import numpy as np

from .geometry import cumulative_s, segment_intersections


class TopologyError(RuntimeError):
    pass


def crossing_sign(t_over, t_under):
    """+1 for a right-handed (positive) crossing, -1 for left-handed."""
    c = t_over[0] * t_under[1] - t_over[1] * t_under[0]
    return 1 if c > 0 else -1


def find_crossings(components, zcodes=None, tie_tol=0.5):
    """Find all crossings of closed curves and (if z codes given) over/under.

    Returns a list of crossing dicts:
        id, p (x, y),
        a / b      : {"comp", "seg", "t", "s"} for the two strands
        over / under (only if zcodes given): "a" or "b" mapped into
                     {"comp", "s", "tangent"} records
        sign       : +1 / -1 (only if zcodes given)
    """
    raw = segment_intersections(components)
    cums = [cumulative_s(P)[0] for P in components]
    out = []
    for k, r in enumerate(raw):
        rec = {"id": k, "p": np.asarray(r["p"], float)}
        for tag, c, i, t in (("a", r["ca"], r["ia"], r["ta"]), ("b", r["cb"], r["ib"], r["tb"])):
            P = components[c]
            j = (i + 1) % len(P)
            seg = P[j] - P[i]
            L = float(np.linalg.norm(seg))
            rec[tag] = {"comp": c, "seg": i, "t": t, "s": float(cums[c][i] + t * L),
                        "tangent": seg / max(L, 1e-12)}
            if zcodes is not None:
                z = zcodes[c]
                rec[tag]["z"] = float((1 - t) * z[i] + t * z[j])
        if zcodes is not None:
            za, zb = rec["a"]["z"], rec["b"]["z"]
            if abs(za - zb) < tie_tol:
                raise TopologyError(f"ambiguous crossing at {rec['p']} (z {za:.2f} vs {zb:.2f})")
            over, under = (rec["a"], rec["b"]) if za > zb else (rec["b"], rec["a"])
            rec["over"], rec["under"] = over, under
            rec["sign"] = crossing_sign(over["tangent"], under["tangent"])
        out.append(rec)
    return out

def _events(crossings, n_comp):
    """Per component, the sorted list of (s, crossing index, strand tag)."""
    ev = [[] for _ in range(n_comp)]
    for k, c in enumerate(crossings):
        for tag in ("a", "b"):
            ev[c[tag]["comp"]].append((c[tag]["s"], k, tag))
    for e in ev:
        e.sort()
    return ev




def assign_alternating(crossings, n_comp, first_over="a"):
    """Alternating over/under for a planar shadow.

    Returns, for each crossing, which strand tag ("a" or "b") is over.
    Raises if the shadow does not admit a consistent alternating assignment
    (cannot happen for connected planar curves, but checked anyway).
    """
    if not crossings:
        return []
    ev = _events(crossings, n_comp)
    over = [None] * len(crossings)
    # state[(k, tag)] = True if this passage is over
    state = {}
    # BFS over components through shared crossings
    pending = [(0, first_over)]
    done_comp = set()
    while pending:
        k, tag = pending.pop()
        c0 = crossings[k][tag]["comp"]
        if c0 in done_comp:
            continue
        e = ev[c0]
        start = next(i for i, x in enumerate(e) if x[1] == k and x[2] == tag)
        if (k, tag) not in state:
            state[(k, tag)] = True
        val = state[(k, tag)]
        n = len(e)
        for step in range(n):
            s, kk, tt = e[(start + step) % n]
            want = val if step % 2 == 0 else (not val)
            if (kk, tt) in state and state[(kk, tt)] != want:
                raise TopologyError("shadow does not alternate consistently")
            state[(kk, tt)] = want
            other = "b" if tt == "a" else "a"
            if (kk, other) in state and state[(kk, other)] == want:
                raise TopologyError("both strands over at a crossing")
            state[(kk, other)] = not want
            oc = crossings[kk][other]["comp"]
            if oc not in done_comp and oc != c0:
                pending.append((kk, other))
        done_comp.add(c0)
    for k in range(len(crossings)):
        over[k] = "a" if state.get((k, "a"), True) else "b"
    return over

def zcode_from_assignment(components, crossings, over_tags, half_window_max=12.0, frac=0.45):
    """Build per-vertex z codes realising a given over/under assignment."""
    n_comp = len(components)
    zs = [np.zeros(len(P)) for P in components]
    cums, totals = zip(*[cumulative_s(P) for P in components])
    ev = _events(crossings, n_comp)
    for c in range(n_comp):
        e = ev[c]
        if not e:
            continue
        S = np.array([x[0] for x in e])
        L = totals[c]
        n = len(e)
        for i, (s, k, tag) in enumerate(e):
            prev_gap = (s - S[i - 1]) % L if n > 1 else L
            next_gap = (S[(i + 1) % n] - s) % L if n > 1 else L
            w = min(half_window_max, frac * prev_gap, frac * next_gap)
            sign = 1.0 if over_tags[k] == tag else -1.0
            d = (cums[c] - s + L / 2) % L - L / 2
            m = np.abs(d) <= w
            zs[c][m] = sign
    return zs


def alexander_polynomial(crossings, comp_length, comp=0):
    """Alexander polynomial of one component (ignoring other components).

    ``crossings`` must have "over"/"under" records with "comp" and "s", and a
    "sign". Returns a tuple of integer coefficients, normalised so that the
    polynomial has a non-zero constant term and Delta(1) = +1.
    """
    cr = [c for c in crossings if c["over"]["comp"] == comp and c["under"]["comp"] == comp]
    n = len(cr)
    if n <= 1:
        return (1,)
    L = comp_length
    under_s = np.array([c["under"]["s"] for c in cr])
    order = np.argsort(under_s)
    us = under_s[order]
    rank = np.empty(n, int)
    rank[order] = np.arange(n)

    def arc_of(s):
        # arc k runs from us[k] to us[k+1]
        k = np.searchsorted(us, s % L, side="right") - 1
        return int(k % n)

    N = 1
    while N < 2 * n + 2:
        N *= 2
    roots = np.exp(2j * np.pi * np.arange(N) / N)
    vals = np.empty(N, complex)
    rows = []
    for i, c in enumerate(cr):
        k = int(rank[i])
        rows.append((arc_of(c["over"]["s"]), (k - 1) % n, k, c["sign"]))
    for m, t in enumerate(roots):
        M = np.zeros((n, n), complex)
        for r, (o, inc, out, sg) in enumerate(rows):
            M[r, o] += 1 - t
            if sg > 0:
                M[r, inc] += t
                M[r, out] += -1
            else:
                M[r, inc] += -1
                M[r, out] += t
        vals[m] = np.linalg.det(M[:-1, :-1])
    coef = np.fft.fft(vals) / N  # coef[k] multiplies t^k
    real = np.round(coef.real).astype(int)
    if np.max(np.abs(coef - real)) > 1e-6:
        raise TopologyError("Alexander polynomial evaluation not integral")
    nz = np.nonzero(real)[0]
    if len(nz) == 0:
        return (0,)
    p = real[nz[0]: nz[-1] + 1]
    if p.sum() < 0:
        p = -p
    return tuple(int(x) for x in p)


def linking_number(crossings, a=0, b=1):
    tot = 0
    for c in crossings:
        comps = {c["over"]["comp"], c["under"]["comp"]}
        if comps == {a, b}:
            tot += c["sign"]
    return tot / 2.0


def writhe(crossings):
    return int(sum(c["sign"] for c in crossings))


def identify(crossings, comp_lengths, knots_table):
    """Return the catalogue name whose invariants match, or None."""
    n_comp = len(comp_lengths)
    if n_comp == 1:
        delta = alexander_polynomial(crossings, comp_lengths[0], 0)
        hits = [k for k, v in knots_table.items() if v.n_components == 1 and tuple(v.alexander) == delta]
        return hits, {"alexander": delta}
    lk = linking_number(crossings, 0, 1)
    comps = [alexander_polynomial(crossings, comp_lengths[i], i) for i in range(n_comp)]
    hits = [k for k, v in knots_table.items()
            if v.n_components == n_comp and abs(v.linking) == abs(lk)
            and all(tuple(cp) == (1,) for cp in comps)]
    return hits, {"linking_number": lk, "component_alexander": comps}
