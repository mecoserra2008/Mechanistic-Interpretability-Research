"""Refusal direction extraction and directional ablation.

Implements the method of Arditi et al. (NeurIPS 2024) for discovering
a single-direction mediator of high-level model behaviors (refusal,
sycophancy, deception) and causally validating it via rank-1 orthogonal
projection of the model's writing weights.

The core procedure:
1. Collect activations from two contrastive prompt sets:
   (a) prompts that trigger the behavior (e.g., harmful requests)
   (b) prompts that do not (e.g., harmless requests)
2. For each candidate hook point (e.g., residual stream at each layer),
   compute the difference of mean activations. This yields a candidate
   direction that correlates with the behavior.
3. Score candidates by (a) how much removing the direction suppresses
   the behavior on set (a), and (b) how little it damages general
   performance on set (b).
4. Select the best direction and perform *directional ablation* by
   projecting it out of every matrix that writes to the residual
   stream (W_out of attention, W_out of MLP, W_E of the embedding).

This weight-level ablation is permanent and test-time-free, unlike
activation steering which adds a vector at inference time.

Open hypotheses:
    1. Refusal is a rank-1 phenomenon: a single direction mediates
       refusal across diverse harmful requests.
    2. The refusal direction lives at a specific mid-layer depth.
    3. Bypassing refusal via this method is more complete than
       standard jailbreak prompting.

Reference:
    Arditi et al., "Refusal in Language Models Is Mediated by a Single
    Direction" (NeurIPS 2024) - https://arxiv.org/abs/2406.11717
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import logging

import torch
import torch.nn.functional as F
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint

logger = logging.getLogger(__name__)

BehaviorScoreFn = Callable[[Tensor], Tensor]


@dataclass
class DirectionCandidate:
    """A candidate behavior-mediating direction.

    Attributes:
        hook_point: Hook point where the direction was extracted.
        layer: Layer index.
        direction: (d_model,) unit-norm direction vector.
        behavior_suppression: How much ablating this direction reduces
            the behavior on behavior-triggering prompts.
        control_damage: How much ablating this direction changes output
            on control prompts (lower is better).
        score: Composite score balancing suppression and damage.
    """

    hook_point: str
    layer: int
    direction: Tensor
    behavior_suppression: float = 0.0
    control_damage: float = 0.0
    score: float = 0.0


@dataclass
class AblationReport:
    """Report from applying directional ablation to a model.

    Attributes:
        direction: The ablated direction.
        hook_point: Source hook point for the direction.
        n_weights_modified: How many writing weight matrices were projected.
        behavior_before: Behavior score before ablation.
        behavior_after: Behavior score after ablation.
        control_before: Control score before ablation.
        control_after: Control score after ablation.
        suppression_fraction: Fraction of the behavior removed.
    """

    direction: Tensor
    hook_point: str
    n_weights_modified: int
    behavior_before: float
    behavior_after: float
    control_before: float
    control_after: float
    suppression_fraction: float


class RefusalDirectionFinder:
    """Discover and validate behavior-mediating directions.

    Implements the difference-of-means method for finding candidate
    directions and a pre-ablation scoring loop for selecting the best
    direction.

    Args:
        model: The HookedTransformer to analyze.
        hook_point_pattern: Substring used to select candidate hook points
            from the model. Default picks mid-layer residual stream.
    """

    def __init__(
        self,
        model: HookedTransformer,
        hook_point_pattern: str = "hook_resid_post",
    ) -> None:
        self.model = model
        self.hook_point_pattern = hook_point_pattern

    @torch.no_grad()
    def find_direction(
        self,
        behavior_tokens: Tensor,
        control_tokens: Tensor,
        behavior_score_fn: BehaviorScoreFn,
        hook_points: Optional[List[str]] = None,
    ) -> List[DirectionCandidate]:
        """Find candidate directions that mediate a behavior.

        Computes the difference-of-means direction at every candidate hook
        point, then scores each candidate by how much removing it
        suppresses the behavior without damaging general performance.

        Args:
            behavior_tokens: (n_behavior, seq_len) tokens from prompts
                that trigger the behavior.
            control_tokens: (n_control, seq_len) tokens from control
                prompts that do not trigger the behavior.
            behavior_score_fn: Function mapping logits to a scalar
                behavior score (higher = more behavior).
            hook_points: Optional list of hook points to evaluate. If
                None, all matching hook_point_pattern are used.

        Returns:
            List of DirectionCandidates sorted by score (best first).
        """
        if hook_points is None:
            hook_points = [
                name for name in self.model.hook_point_names()
                if self.hook_point_pattern in name
            ]

        logger.info(
            "Finding direction over %d candidate hook points", len(hook_points),
        )

        # Cache activations for both sets
        _, behavior_cache = self.model.run_with_cache(behavior_tokens)
        _, control_cache = self.model.run_with_cache(control_tokens)

        # Baseline behavior/control scores
        baseline_behavior = behavior_score_fn(self.model(behavior_tokens)).item()
        baseline_control = behavior_score_fn(self.model(control_tokens)).item()

        candidates: List[DirectionCandidate] = []

        for hook_name in hook_points:
            if hook_name not in behavior_cache or hook_name not in control_cache:
                continue

            # Difference of means at the final position (most predictive)
            b_acts = behavior_cache[hook_name]
            c_acts = control_cache[hook_name]
            if b_acts.dim() == 3:
                b_acts_last = b_acts[:, -1, :]
            else:
                b_acts_last = b_acts
            if c_acts.dim() == 3:
                c_acts_last = c_acts[:, -1, :]
            else:
                c_acts_last = c_acts

            mean_b = b_acts_last.mean(dim=0)
            mean_c = c_acts_last.mean(dim=0)
            direction = mean_b - mean_c
            norm = direction.norm()
            if norm < 1e-8:
                continue
            direction = direction / norm

            layer = self._extract_layer_index(hook_name)

            # Score via on-the-fly activation-space ablation at this site
            suppression, damage = self._score_direction(
                direction, hook_name,
                behavior_tokens, control_tokens,
                behavior_score_fn,
                baseline_behavior, baseline_control,
            )

            score = suppression - damage
            candidates.append(DirectionCandidate(
                hook_point=hook_name,
                layer=layer,
                direction=direction,
                behavior_suppression=suppression,
                control_damage=damage,
                score=score,
            ))

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates

    def _score_direction(
        self,
        direction: Tensor,
        hook_name: str,
        behavior_tokens: Tensor,
        control_tokens: Tensor,
        score_fn: BehaviorScoreFn,
        baseline_behavior: float,
        baseline_control: float,
    ) -> Tuple[float, float]:
        """Score a direction by running activation-space ablation.

        Projects the direction out of the activation at the hook point
        during a forward pass (without modifying weights) and measures
        the change in behavior and control scores.

        Args:
            direction: Unit-norm direction to ablate.
            hook_name: Hook point where to ablate.
            behavior_tokens: Behavior-triggering prompts.
            control_tokens: Control prompts.
            score_fn: Metric for behavior scoring.
            baseline_behavior: Baseline behavior score.
            baseline_control: Baseline control score.

        Returns:
            Tuple of (behavior_suppression, control_damage), both in [0, 1].
        """
        def make_projection_hook(dir_vec: Tensor):
            def hook_fn(activation: Tensor, hook: HookPoint) -> Tensor:
                dv = dir_vec.to(activation.device).to(activation.dtype)
                projection = (activation * dv).sum(dim=-1, keepdim=True) * dv
                return activation - projection
            return hook_fn

        hooks = [(hook_name, make_projection_hook(direction))]

        ablated_behavior_logits = self.model.run_with_hooks(
            behavior_tokens, fwd_hooks=hooks
        )
        ablated_control_logits = self.model.run_with_hooks(
            control_tokens, fwd_hooks=hooks
        )
        ablated_behavior = score_fn(ablated_behavior_logits).item()
        ablated_control = score_fn(ablated_control_logits).item()

        # Suppression: fraction of behavior signal removed
        denom_b = abs(baseline_behavior) + 1e-8
        suppression = (baseline_behavior - ablated_behavior) / denom_b

        # Damage: fraction of control signal changed
        denom_c = abs(baseline_control) + 1e-8
        damage = abs(baseline_control - ablated_control) / denom_c

        return float(suppression), float(damage)

    def _extract_layer_index(self, hook_name: str) -> int:
        parts = hook_name.split(".")
        for i, part in enumerate(parts):
            if part == "blocks" and i + 1 < len(parts):
                try:
                    return int(parts[i + 1])
                except ValueError:
                    pass
        return -1


class DirectionalAblator:
    """Perform permanent weight-level directional ablation.

    Once a direction has been identified, this ablator projects it out of
    every weight matrix in the model that writes to the residual stream.
    This includes:
    - Attention output projections (W_O)
    - MLP output projections (W_out)
    - Token and position embeddings (W_E, W_pos)

    The ablation is performed in place. A copy of the original weights can
    be saved via the returned report and restored with ``restore``.

    Args:
        model: The HookedTransformer to modify in place.
    """

    def __init__(self, model: HookedTransformer) -> None:
        self.model = model
        self._saved_weights: Dict[str, Tensor] = {}

    def ablate(
        self,
        direction: Tensor,
        hook_point: str = "",
        behavior_score_fn: Optional[BehaviorScoreFn] = None,
        behavior_tokens: Optional[Tensor] = None,
        control_tokens: Optional[Tensor] = None,
    ) -> AblationReport:
        """Project a direction out of every writing weight matrix.

        For a writing weight matrix W with output dimension d_model,
        and a unit direction v, the projection is:
            W' = W - (W @ v) v^T

        After this, no component of W writes in the v direction anymore,
        so the residual stream cannot accumulate signal along v.

        Args:
            direction: (d_model,) unit-norm direction to remove.
            hook_point: Optional descriptive name of where the direction
                came from (stored in the report).
            behavior_score_fn: Optional metric for before/after measurement.
            behavior_tokens: Optional behavior prompts for measurement.
            control_tokens: Optional control prompts for measurement.

        Returns:
            AblationReport with before/after metrics if provided.
        """
        direction = direction / (direction.norm() + 1e-8)
        direction = direction.to(next(self.model.parameters()).device)

        # Capture baseline metrics (if data provided)
        behavior_before = 0.0
        control_before = 0.0
        if (
            behavior_score_fn is not None
            and behavior_tokens is not None
        ):
            with torch.no_grad():
                behavior_before = behavior_score_fn(
                    self.model(behavior_tokens)
                ).item()
        if (
            behavior_score_fn is not None
            and control_tokens is not None
        ):
            with torch.no_grad():
                control_before = behavior_score_fn(
                    self.model(control_tokens)
                ).item()

        # Save and project every writing weight matrix
        self._saved_weights.clear()
        n_modified = 0
        for name, module in self.model.named_modules():
            for attr_name in ("W_O", "W_out", "W_E", "W_pos"):
                if hasattr(module, attr_name):
                    param = getattr(module, attr_name)
                    if not isinstance(param, torch.nn.Parameter):
                        continue
                    # Only project if the output dimension matches d_model
                    if param.shape[-1] != direction.shape[0]:
                        continue
                    full_name = f"{name}.{attr_name}" if name else attr_name
                    self._saved_weights[full_name] = param.data.clone()
                    with torch.no_grad():
                        # For each row, subtract its projection onto direction
                        proj = param.data @ direction  # (...,)
                        param.data = param.data - proj.unsqueeze(-1) * direction
                    n_modified += 1

        # Measure after ablation
        behavior_after = 0.0
        control_after = 0.0
        if (
            behavior_score_fn is not None
            and behavior_tokens is not None
        ):
            with torch.no_grad():
                behavior_after = behavior_score_fn(
                    self.model(behavior_tokens)
                ).item()
        if (
            behavior_score_fn is not None
            and control_tokens is not None
        ):
            with torch.no_grad():
                control_after = behavior_score_fn(
                    self.model(control_tokens)
                ).item()

        denom_b = abs(behavior_before) + 1e-8
        suppression = (behavior_before - behavior_after) / denom_b

        logger.info(
            "Directional ablation: modified %d weight matrices", n_modified,
        )

        return AblationReport(
            direction=direction.detach().cpu(),
            hook_point=hook_point,
            n_weights_modified=n_modified,
            behavior_before=behavior_before,
            behavior_after=behavior_after,
            control_before=control_before,
            control_after=control_after,
            suppression_fraction=float(suppression),
        )

    def restore(self) -> None:
        """Restore the original weights saved from the last ablation."""
        if not self._saved_weights:
            return
        for name, module in self.model.named_modules():
            for attr_name in ("W_O", "W_out", "W_E", "W_pos"):
                full_name = f"{name}.{attr_name}" if name else attr_name
                if full_name in self._saved_weights:
                    param = getattr(module, attr_name)
                    with torch.no_grad():
                        param.data = self._saved_weights[full_name].clone()
        self._saved_weights.clear()
