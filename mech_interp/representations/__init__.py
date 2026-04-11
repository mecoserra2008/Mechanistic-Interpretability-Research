"""Linear representation analysis: function vectors, task vectors, concept erasure.

Implements tools for studying how models represent abstract computations
and concepts as linear structures in activation space. Covers:

- Function Vectors (Todd et al. 2024): compact vector representations
  of in-context learning tasks extracted from attention heads.
- Task Vectors (Hendel et al. 2023): similar concept, extracted from
  residual stream at specific layers.
- Linear Representation Hypothesis tests (Park et al. 2023): causal
  inner product and subspace isolation.
- Concept Erasure: LEACE, INLP, and rank-1 ablation methods for
  removing concepts from representations.

References:
    Todd et al., "Function Vectors in Large Language Models" (ICLR 2024)
    Hendel et al., "In-Context Learning Creates Task Vectors" (EMNLP 2023)
    Park et al., "The Linear Representation Hypothesis and the
    Geometry of Large Language Models" (2023)
    Belrose et al., "LEACE: Perfect Linear Concept Erasure in
    Closed Form" (NeurIPS 2023)
"""

from mech_interp.representations.function_vectors import (
    FunctionVectorExtractor,
    FunctionVector,
)
from mech_interp.representations.task_vectors import (
    TaskVectorExtractor,
    TaskVector,
)
from mech_interp.representations.linear_rep_hypothesis import (
    LinearRepresentationTester,
    LRHReport,
)
from mech_interp.representations.concept_erasure import (
    LEACEEraser,
    INLPEraser,
    Rank1Eraser,
    ErasureReport,
)

__all__ = [
    "FunctionVectorExtractor",
    "FunctionVector",
    "TaskVectorExtractor",
    "TaskVector",
    "LinearRepresentationTester",
    "LRHReport",
    "LEACEEraser",
    "INLPEraser",
    "Rank1Eraser",
    "ErasureReport",
]
