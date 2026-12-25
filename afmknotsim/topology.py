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


def _events(crossings, n_comp):
    """Per component, the sorted list of (s, crossing index, strand tag)."""
    ev = [[] for _ in range(n_comp)]
    for k, c in enumerate(crossings):
        for tag in ("a", "b"):
            ev[c[tag]["comp"]].append((c[tag]["s"], k, tag))
    for e in ev:
        e.sort()
    return ev
