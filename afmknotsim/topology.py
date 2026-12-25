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
