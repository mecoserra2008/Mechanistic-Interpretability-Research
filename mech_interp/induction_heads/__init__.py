"""Induction head detection and analysis.

Induction heads are attention heads that implement a "match and copy" algorithm:
given a pattern A B ... A, they predict B. They are believed to be a key
mechanism for in-context learning in transformer models.

The induction circuit is a two-layer composition:
1. Previous token head: attends from token B to token A (one position back)
2. Induction head: uses the QK circuit to match the current A with previous A,
   then copies B using the OV circuit

References:
    - "In-context Learning and Induction Heads" (Olsson et al., 2022)
      https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads
    - "A Mathematical Framework for Transformer Circuits" (Elhage et al., 2021)
"""

from mech_interp.induction_heads.detection import detect_induction_heads
from mech_interp.induction_heads.scoring import compute_induction_score, compute_prefix_matching_score
from mech_interp.induction_heads.analysis import analyze_induction_circuit, InductionCircuit

__all__ = [
    "detect_induction_heads",
    "compute_induction_score",
    "compute_prefix_matching_score",
    "analyze_induction_circuit",
    "InductionCircuit",
]
