"""Circuit completeness verification and residual analysis.

Existing circuit discovery methods (ACDC, edge attribution) focus on
finding *minimal* circuits - the smallest subgraph that reproduces a
behavior. However, minimality is necessary but not sufficient for
understanding: a circuit may be minimal yet incomplete, missing
components that contribute to the behavior in subtle ways.

This module tests circuit completeness by:
1. **Residual analysis**: What information is NOT captured by the circuit?
2. **Knockout consistency**: Does the circuit's behavior degrade gracefully?
3. **Information-theoretic measures**: How much mutual information exists
   between the circuit and the residual?
4. **Complementary circuit search**: Are there alternative circuits that
   achieve similar faithfulness?

Open hypotheses tested:
    1. Minimal circuits found by ACDC systematically miss "helper" components
       that improve robustness but aren't strictly necessary.
    2. The residual (non-circuit) computation carries significant information
       about the task, even when the circuit has high faithfulness.
    3. Circuit completeness increases with the strictness of the faithfulness
       threshold used during discovery.
    4. Real circuits have redundant pathways that any single minimal circuit
       will miss.

Reference:
    Conmy et al., "Towards Automated Circuit Discovery" (2023)
    Goldowsky-Dill et al., "Localizing Model Behavior with Path Patching" (2023)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

import logging

import torch
from torch import Tensor

from mech_interp.circuit_discovery.subgraph import Circuit
from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint

logger = logging.getLogger(__name__)

MetricFn = Callable[[Tensor], Tensor]


@dataclass
class CompletenessReport:
    """Comprehensive circuit completeness analysis report.

    Attributes:
        faithfulness: Fraction of behavior preserved by the circuit.
        residual_information: Information in the non-circuit components.
        knockout_degradation: How gracefully the circuit degrades.
        redundancy_score: Degree of redundant pathways detected.
        missing_components: Components likely missing from the circuit.
        complementary_faithfulness: Faithfulness of the complement circuit.
        completeness_score: Overall completeness estimate [0, 1].
        details: Additional analysis details.
    """

    faithfulness: float
    residual_information: float
    knockout_degradation: Dict[str, float]
    redundancy_score: float
    missing_components: List[str]
    complementary_faithfulness: float
    completeness_score: float
    details: Dict[str, float] = field(default_factory=dict)


class CompletenessVerifier:
    """Verify the completeness of discovered circuits.

    Goes beyond faithfulness testing to assess whether a circuit
    captures the *full* computation or just the most important parts.
    A circuit with 95% faithfulness might still be missing components
    that matter for edge cases, robustness, or subtle behaviors.

    Args:
        model: HookedTransformer model.
        metric_fn: Function mapping logits to a scalar metric.
    """

    def __init__(
        self,
        model: HookedTransformer,
        metric_fn: MetricFn,
    ) -> None:
        self.model = model
        self.metric_fn = metric_fn

    @torch.no_grad()
    def verify(
        self,
        circuit: Circuit,
        tokens: Tensor,
        corrupt_tokens: Optional[Tensor] = None,
    ) -> CompletenessReport:
        """Run full completeness analysis on a circuit.

        Args:
            circuit: The discovered circuit to verify.
            tokens: (batch, seq_len) clean input tokens.
            corrupt_tokens: Optional (batch, seq_len) corrupted tokens
                for contrastive analysis.

        Returns:
            CompletenessReport with all analysis results.
        """
        logger.info(
            "Verifying completeness of circuit with %d nodes, %d edges",
            len(circuit.nodes), len(circuit.edges),
        )

        # 1. Faithfulness
        faithfulness = circuit.verify_faithfulness(
            self.model, tokens, self.metric_fn
        )

        # 2. Residual information
        residual_info = self._measure_residual_information(circuit, tokens)

        # 3. Knockout degradation
        knockout_deg = self._knockout_degradation(circuit, tokens)

        # 4. Redundancy
        redundancy = self._measure_redundancy(circuit, tokens)

        # 5. Missing components
        missing = self._find_missing_components(circuit, tokens)

        # 6. Complementary circuit
        comp_faith = self._complementary_faithfulness(circuit, tokens)

        # Compute overall completeness score
        completeness = self._compute_completeness_score(
            faithfulness, residual_info, comp_faith, redundancy,
        )

        return CompletenessReport(
            faithfulness=faithfulness,
            residual_information=residual_info,
            knockout_degradation=knockout_deg,
            redundancy_score=redundancy,
            missing_components=missing,
            complementary_faithfulness=comp_faith,
            completeness_score=completeness,
            details={
                "n_circuit_nodes": float(len(circuit.nodes)),
                "n_circuit_edges": float(len(circuit.edges)),
                "n_missing_candidates": float(len(missing)),
            },
        )

    def _measure_residual_information(
        self,
        circuit: Circuit,
        tokens: Tensor,
    ) -> float:
        """Measure information in non-circuit components.

        If the circuit is complete, ablating the circuit should destroy
        the behavior completely, meaning the residual carries no task-relevant
        information. If it does, the circuit is incomplete.

        Args:
            circuit: The circuit to test.
            tokens: Input tokens.

        Returns:
            Residual information score [0, 1]. Higher means more information
            outside the circuit (less complete).
        """
        # Full model metric
        full_logits = self.model(tokens)
        full_metric = self.metric_fn(full_logits).item()

        if abs(full_metric) < 1e-12:
            return 0.0

        # Ablate only the circuit (keep everything else)
        circuit_nodes = circuit.nodes
        all_hooks = set(self.model.hook_point_names())
        keep_nodes = all_hooks - circuit_nodes

        # Zero out circuit nodes, keep residual
        def make_zero_hook(hook_name: str):
            def hook_fn(activation: Tensor, hook: HookPoint) -> Tensor:
                return torch.zeros_like(activation)
            return hook_fn

        fwd_hooks = [
            (name, make_zero_hook(name))
            for name in circuit_nodes
            if name in all_hooks
        ]

        residual_logits = self.model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)
        residual_metric = self.metric_fn(residual_logits).item()

        # Residual information = fraction of metric preserved by residual alone
        return abs(residual_metric / (full_metric + 1e-10))

    def _knockout_degradation(
        self,
        circuit: Circuit,
        tokens: Tensor,
    ) -> Dict[str, float]:
        """Measure how gracefully the circuit degrades under knockouts.

        A complete circuit should degrade smoothly when nodes are removed
        (each node contributes a fraction of the behavior). An incomplete
        circuit might show catastrophic degradation when key nodes are
        removed, or no degradation (nodes are redundant/unnecessary).

        Args:
            circuit: The circuit to test.
            tokens: Input tokens.

        Returns:
            Dict mapping node names to their knockout impact.
        """
        full_logits = self.model(tokens)
        full_metric = self.metric_fn(full_logits).item()

        knockouts = {}
        for node_name in circuit.nodes:
            # Run circuit with this node knocked out
            ablated_nodes = set(self.model.hook_point_names()) - circuit.nodes
            ablated_nodes.add(node_name)  # Also ablate this circuit node

            def make_zero_hook(hook_name: str):
                def hook_fn(activation: Tensor, hook: HookPoint) -> Tensor:
                    return torch.zeros_like(activation)
                return hook_fn

            fwd_hooks = [
                (name, make_zero_hook(name))
                for name in ablated_nodes
            ]

            knocked_logits = self.model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)
            knocked_metric = self.metric_fn(knocked_logits).item()

            # Impact = how much metric drops when this node is removed
            impact = abs(full_metric - knocked_metric) / (abs(full_metric) + 1e-10)
            knockouts[node_name] = impact

        return knockouts

    def _measure_redundancy(
        self,
        circuit: Circuit,
        tokens: Tensor,
    ) -> float:
        """Measure the degree of redundancy in the circuit.

        Redundancy = the circuit can lose nodes without losing much
        behavior. High redundancy suggests the circuit has overlapping
        pathways.

        Args:
            circuit: The circuit to test.
            tokens: Input tokens.

        Returns:
            Redundancy score [0, 1]. Higher = more redundant.
        """
        if len(circuit.nodes) == 0:
            return 0.0

        knockouts = self._knockout_degradation(circuit, tokens)

        # Redundancy: average fraction of behavior preserved after knockout
        preserved_fractions = [1.0 - impact for impact in knockouts.values()]
        if not preserved_fractions:
            return 0.0

        return sum(preserved_fractions) / len(preserved_fractions)

    def _find_missing_components(
        self,
        circuit: Circuit,
        tokens: Tensor,
        impact_threshold: float = 0.05,
    ) -> List[str]:
        """Find components NOT in the circuit that still affect the behavior.

        These are candidate missing components - they're not in the
        discovered circuit but ablating them changes the output.

        Args:
            circuit: The discovered circuit.
            tokens: Input tokens.
            impact_threshold: Minimum impact to be considered "missing".

        Returns:
            List of hook point names that may be missing from the circuit.
        """
        full_logits = self.model(tokens)
        full_metric = self.metric_fn(full_logits).item()

        all_hooks = set(self.model.hook_point_names())
        non_circuit = all_hooks - circuit.nodes

        missing = []
        for hook_name in non_circuit:
            # Ablate just this non-circuit component
            def make_zero_hook(name: str):
                def hook_fn(activation: Tensor, hook: HookPoint) -> Tensor:
                    return torch.zeros_like(activation)
                return hook_fn

            fwd_hooks = [(hook_name, make_zero_hook(hook_name))]
            ablated_logits = self.model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)
            ablated_metric = self.metric_fn(ablated_logits).item()

            impact = abs(full_metric - ablated_metric) / (abs(full_metric) + 1e-10)
            if impact > impact_threshold:
                missing.append(hook_name)

        return missing

    def _complementary_faithfulness(
        self,
        circuit: Circuit,
        tokens: Tensor,
    ) -> float:
        """Measure the faithfulness of the complement circuit.

        The complement is everything NOT in the circuit. If the circuit
        is complete, the complement should have zero faithfulness. Non-zero
        complementary faithfulness indicates incompleteness.

        Args:
            circuit: The circuit to test.
            tokens: Input tokens.

        Returns:
            Faithfulness of the complement [0, 1].
        """
        full_logits = self.model(tokens)
        full_metric = self.metric_fn(full_logits).item()

        if abs(full_metric) < 1e-12:
            return 0.0

        # Ablate everything IN the circuit, keep complement
        all_hooks = set(self.model.hook_point_names())

        def make_zero_hook(hook_name: str):
            def hook_fn(activation: Tensor, hook: HookPoint) -> Tensor:
                return torch.zeros_like(activation)
            return hook_fn

        fwd_hooks = [
            (name, make_zero_hook(name))
            for name in circuit.nodes
            if name in all_hooks
        ]

        comp_logits = self.model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)
        comp_metric = self.metric_fn(comp_logits).item()

        return abs(comp_metric / (full_metric + 1e-10))

    def _compute_completeness_score(
        self,
        faithfulness: float,
        residual_info: float,
        complementary_faith: float,
        redundancy: float,
    ) -> float:
        """Compute an overall completeness score.

        A complete circuit has:
        - High faithfulness (it reproduces the behavior)
        - Low residual information (nothing important is left out)
        - Low complementary faithfulness (complement can't do the task)
        - Moderate redundancy (some redundancy is natural)

        Args:
            faithfulness: Circuit faithfulness.
            residual_info: Information in the residual.
            complementary_faith: Complement's faithfulness.
            redundancy: Redundancy score.

        Returns:
            Completeness score [0, 1].
        """
        score = (
            0.3 * faithfulness
            + 0.3 * (1.0 - residual_info)
            + 0.3 * (1.0 - complementary_faith)
            + 0.1 * (1.0 - abs(redundancy - 0.5))  # Moderate redundancy is optimal
        )
        return max(min(score, 1.0), 0.0)
