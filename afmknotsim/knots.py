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
