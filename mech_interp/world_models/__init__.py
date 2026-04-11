"""World models that require less training.

Compact models of dynamics that generalize from small datasets by
enforcing strong inductive biases: latent dynamics, meta-learning,
symbolic structure, and physics constraints. These are the key
building blocks for moving beyond LLM-scale training toward sample-
efficient models of the real world.

Modules:
    dreamer_style       - DreamerV3-style latent dynamics world model
    meta_learning       - MAML / Reptile for few-shot adaptation
    structural_priors   - Hard inductive biases as constraints
    causal_world_model  - Structural causal world model with interventions

References:
    Hafner et al., "Mastering Diverse Domains through World Models
    (DreamerV3)" (2023) - https://arxiv.org/abs/2301.04104
    Finn et al., "Model-Agnostic Meta-Learning" (ICML 2017)
    Nichol et al., "On First-Order Meta-Learning Algorithms" (2018)
    Scholkopf et al., "Toward Causal Representation Learning" (IEEE 2021)
"""

from mech_interp.world_models.dreamer_style import (
    LatentWorldModel,
    DreamerConfig,
    RecurrentStateSpaceModel,
)
from mech_interp.world_models.meta_learning import (
    MAML,
    Reptile,
    MetaLearningConfig,
)
from mech_interp.world_models.structural_priors import (
    StructuredPriorNetwork,
    SymmetryConstraint,
    MonotonicNN,
)
from mech_interp.world_models.causal_world_model import (
    CausalWorldModel,
    StructuralCausalModel,
    InterventionReport,
)

__all__ = [
    "LatentWorldModel",
    "DreamerConfig",
    "RecurrentStateSpaceModel",
    "MAML",
    "Reptile",
    "MetaLearningConfig",
    "StructuredPriorNetwork",
    "SymmetryConstraint",
    "MonotonicNN",
    "CausalWorldModel",
    "StructuralCausalModel",
    "InterventionReport",
]
