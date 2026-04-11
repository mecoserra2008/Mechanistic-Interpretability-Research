"""Feature steering and targeted intervention system.

Uses discovered SAE features and circuit knowledge to perform targeted
modifications of model behavior. This bridges the gap between
*understanding* model internals and *controlling* them.

Three steering approaches:
1. **Activation Steering**: Add or subtract feature directions from the
   residual stream to strengthen/suppress specific behaviors.
2. **Feature Clamping**: Force SAE features to specific activation levels,
   enabling precise control over individual concepts.
3. **Circuit-Guided Steering**: Use circuit structure to identify the
   optimal intervention points for behavioral modification.

Open hypotheses tested:
    1. Feature steering via SAEs is more precise than raw activation addition
       because SAE features are more monosemantic than neurons.
    2. The effectiveness of steering depends on the layer: middle layers
       are most effective for semantic steering, early layers for syntactic.
    3. Circuit-guided steering (intervening at circuit-identified bottlenecks)
       requires smaller perturbations than blind activation addition.
    4. Steering effects are compositional: steering multiple features
       simultaneously has predictable combined effects.

References:
    - Turner et al., "Activation Addition: Steering Language Models
      Without Optimization" (2023)
    - Templeton et al., "Scaling Monosemanticity" (Anthropic, 2024) -
      Feature steering experiments
    - Zou et al., "Representation Engineering" (2023)
"""

from mech_interp.steering.activation_steering import (
    ActivationSteerer,
    SteeringResult,
    SteeringConfig,
)
from mech_interp.steering.feature_clamping import (
    FeatureClamper,
    ClampingResult,
)
from mech_interp.steering.refusal_direction import (
    RefusalDirectionFinder,
    DirectionalAblator,
    DirectionCandidate,
    AblationReport,
)

__all__ = [
    "ActivationSteerer",
    "SteeringResult",
    "SteeringConfig",
    "FeatureClamper",
    "ClampingResult",
    "RefusalDirectionFinder",
    "DirectionalAblator",
    "DirectionCandidate",
    "AblationReport",
]
