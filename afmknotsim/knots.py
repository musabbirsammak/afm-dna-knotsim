"""Catalogue of knot / catenane types.

Topologies confirmed as imaged in Holmes et al. 2025 (Nat Commun 16:5482,
dataset Gamill et al. 2025, https://orda.shef.ac.uk/articles/dataset/27143238):
  relaxed and supercoiled unknot (2260 bp), right-handed 4-node catenane 4^2_1
  (p4CAT: 1253 + 398 bp), 5-node twist knot 5_2* (pDIR, 5 negative crossings),
  5-node torus knot 5_1 (pINV, 5 positive crossings). The paper also mentions
  3-node knots. 3_1, 4_1, 6_1, 7_1 and the Hopf link are included for wider
  training sets; their chirality defaults follow the torus (positive) / twist
  (negative) families and are assumptions, not data.

``chirality`` is the sign of the writhe of the minimal diagram (+1, -1, or 0
for amphichiral / no preference). ``alexander`` is normalised so the constant
term is non-zero and Delta(1) = +1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

BP_TO_NM = 0.34


dataclass(frozen=True)
class KnotSpec:
    name: str
    template: str
    params: dict
    bp: tuple
    n_components: int
    alexander: tuple = (1,)
    linking: float = 0.0
    chirality: int = 0
    min_crossings: int = 0
    in_dataset: bool = False
    note: str = ""

    @property
    def lengths_nm(self):
        return tuple(b * BP_TO_NM for b in self.bp)


KNOTS = {
    "0_1": KnotSpec("0_1", "circle", {}, (2260,), 1, (1,), 0, 0, 0, True, "relaxed plasmid"),
    "0_1sc": KnotSpec("0_1sc", "plectoneme", {"n": 2}, (2260,), 1, (1,), 0, -1, 0, True,
                      "supercoiled plasmid, two negative crossings"),
    "2^2_1": KnotSpec("2^2_1", "torus2", {"n": 2}, (1253, 398), 2, (1,), 1, +1, 2, False, "Hopf link"),
    "3_1": KnotSpec("3_1", "torus2", {"n": 3}, (2260,), 1, (1, -1, 1), 0, +1, 3, False, "trefoil"),
    "4_1": KnotSpec("4_1", "twist_knot", {"k": 2}, (2260,), 1, (-1, 3, -1), 0, 0, 4, False, "figure-eight"),
    "5_1": KnotSpec("5_1", "torus2", {"n": 5}, (2260,), 1, (1, -1, 1, -1, 1), 0, +1, 5, True,
                    "torus knot, pINV, positive crossings"),
    "5_2": KnotSpec("5_2", "twist_knot", {"k": 3}, (2260,), 1, (2, -3, 2), 0, -1, 5, True,
                    "twist knot, pDIR, negative crossings"),
    "6_1": KnotSpec("6_1", "twist_knot", {"k": 4}, (2260,), 1, (-2, 5, -2), 0, -1, 6, False, "stevedore"),
    "7_1": KnotSpec("7_1", "torus2", {"n": 7}, (2260,), 1, (1, -1, 1, -1, 1, -1, 1), 0, +1, 7, False,
                    "torus knot"),
    "4^2_1": KnotSpec("4^2_1", "torus2", {"n": 4}, (1253, 398), 2, (1,), 2, +1, 4, True,
                      "right-handed 4-node catenane, p4CAT"),
}


DEFAULT_SET = ["0_1", "0_1sc", "3_1", "4_1", "5_1", "5_2", "6_1", "7_1", "4^2_1"]


def get_knot(name: str) -> KnotSpec:
    if name not in KNOTS:
        raise KeyError(f"unknown knot type {name!r}; choose from {sorted(KNOTS)}")
    return KNOTS[name]
