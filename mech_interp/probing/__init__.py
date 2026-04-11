"""Probing classifiers for analyzing learned representations.

Probing trains auxiliary classifiers on internal model representations to
determine what information is encoded at each layer. The linear representation
hypothesis suggests that meaningful concepts are represented as linear
directions in activation space.

References:
    - "A Structural Probe for Finding Syntax in Word Representations" (Hewitt & Manning, 2019)
    - "Designing and Interpreting Probes with Control Tasks" (Hewitt & Liang, 2019)
"""

from mech_interp.probing.linear_probe import LinearProbe
from mech_interp.probing.nonlinear_probe import NonlinearProbe
from mech_interp.probing.concept_probe import ConceptProbe
from mech_interp.probing.mdl_probe import MDLProbe, MDLReport
from mech_interp.probing.world_model_probe import (
    WorldModelProbe,
    WorldModelReport,
)

__all__ = [
    "LinearProbe",
    "NonlinearProbe",
    "ConceptProbe",
    "MDLProbe",
    "MDLReport",
    "WorldModelProbe",
    "WorldModelReport",
]
