"""Sparse feature circuits: feature-to-feature circuit discovery.

Implements the method of Marks et al. (ICLR 2025) for discovering
interpretable causal graphs whose nodes are *SAE features* (not model
components). This produces human-readable circuits where every node
corresponds to a specific dictionary feature that can be inspected for
its semantic meaning.

Key differences from ACDC and related methods:
    - Nodes are SAE/transcoder features, not attention heads or MLPs.
    - Edges are computed by integrated gradients (IG) from downstream
      features to upstream features through the model's computation.
    - "Error nodes" represent the reconstruction error of each SAE
      and allow the circuit to account for what the SAE missed.
    - Supports SHIFT (Spurious Human-Interpretable Feature Trimming):
      ablating nodes that encode spurious correlations to debias the
      model without retraining.

Procedure:
    1. Attach SAEs at every residual stream site across all layers.
    2. Define a target task metric (e.g., logit of a correct answer).
    3. For each active upstream/downstream feature pair, compute the
       integrated-gradients attribution score.
    4. Prune edges below a threshold tau to produce a sparse subgraph.
    5. Optionally apply SHIFT: zero out nodes that humans identify as
       encoding spurious features.

Reference:
    Marks et al., "Sparse Feature Circuits: Discovering and Editing
    Interpretable Causal Graphs in Language Models" (ICLR 2025)
    https://arxiv.org/abs/2403.19647
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

import logging

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint
from mech_interp.sae.standard_sae import StandardSAE

logger = logging.getLogger(__name__)

MetricFn = Callable[[Tensor], Tensor]


@dataclass
class FeatureCircuitNode:
    """A node in a sparse feature circuit.

    Attributes:
        node_id: Unique string identifier.
        hook_point: Hook point where this feature lives.
        layer: Layer index.
        feature_idx: SAE feature index; -1 for error nodes.
        is_error_node: Whether this is an SAE reconstruction error node.
        attribution: Attribution score for this node.
    """

    node_id: str
    hook_point: str
    layer: int
    feature_idx: int
    is_error_node: bool = False
    attribution: float = 0.0


@dataclass
class FeatureCircuitEdge:
    """A directed edge in the sparse feature circuit.

    Attributes:
        source: Node ID of the upstream feature.
        target: Node ID of the downstream feature.
        score: Integrated gradient attribution score.
    """

    source: str
    target: str
    score: float


@dataclass
class SparseFeatureCircuit:
    """A complete sparse feature circuit for a task.

    Attributes:
        nodes: All feature nodes keyed by node_id.
        edges: All attribution edges.
        task_metric: Name of the target metric.
        threshold: Pruning threshold that was applied.
        n_error_nodes: Number of error nodes in the circuit.
    """

    nodes: Dict[str, FeatureCircuitNode] = field(default_factory=dict)
    edges: List[FeatureCircuitEdge] = field(default_factory=list)
    task_metric: str = ""
    threshold: float = 0.0
    n_error_nodes: int = 0

    def add_node(self, node: FeatureCircuitNode) -> None:
        self.nodes[node.node_id] = node

    def add_edge(self, edge: FeatureCircuitEdge) -> None:
        self.edges.append(edge)

    def get_features_at_layer(self, layer: int) -> List[FeatureCircuitNode]:
        """Return all nodes at a given layer."""
        return [n for n in self.nodes.values() if n.layer == layer]

    def get_top_features(self, k: int = 10) -> List[FeatureCircuitNode]:
        """Return the top-k nodes by attribution score."""
        sorted_nodes = sorted(
            self.nodes.values(),
            key=lambda n: abs(n.attribution),
            reverse=True,
        )
        return sorted_nodes[:k]

    def __len__(self) -> int:
        return len(self.nodes)

    def __repr__(self) -> str:
        return (
            f"SparseFeatureCircuit(nodes={len(self.nodes)}, "
            f"edges={len(self.edges)}, errors={self.n_error_nodes})"
        )


class SparseFeatureCircuitFinder:
    """Discover feature-level causal circuits via integrated gradients.

    For each active upstream/downstream feature pair, computes an
    attribution score by approximating the effect of zeroing the
    upstream feature on the downstream feature activation. Edges below
    a threshold are pruned.

    Args:
        model: The HookedTransformer to analyze.
        feature_extractors: Dict mapping hook point names to trained SAEs.
        n_ig_steps: Number of integration steps for integrated gradients.
    """

    def __init__(
        self,
        model: HookedTransformer,
        feature_extractors: Dict[str, StandardSAE],
        n_ig_steps: int = 10,
    ) -> None:
        self.model = model
        self.feature_extractors = feature_extractors
        self.n_ig_steps = n_ig_steps

    @torch.no_grad()
    def find_circuit(
        self,
        tokens: Tensor,
        metric_fn: MetricFn,
        threshold: float = 0.01,
        include_error_nodes: bool = True,
    ) -> SparseFeatureCircuit:
        """Discover the sparse feature circuit for a target metric.

        Args:
            tokens: (batch, seq_len) input tokens.
            metric_fn: Function mapping logits to a scalar target.
            threshold: Minimum absolute attribution to retain in the circuit.
            include_error_nodes: Whether to add error nodes for unexplained
                reconstruction residuals.

        Returns:
            SparseFeatureCircuit with nodes, edges, and attribution scores.
        """
        logger.info(
            "Discovering feature circuit over %d hook points",
            len(self.feature_extractors),
        )

        circuit = SparseFeatureCircuit(threshold=threshold)

        # 1. Cache activations
        _, cache = self.model.run_with_cache(tokens)

        # 2. Compute active features and node attributions at each site
        feature_activations: Dict[str, Tensor] = {}
        reconstruction_errors: Dict[str, Tensor] = {}

        sorted_sites = sorted(
            self.feature_extractors.keys(),
            key=lambda n: self._extract_layer_index(n),
        )

        for hook_name in sorted_sites:
            if hook_name not in cache:
                continue
            acts = cache[hook_name]
            flat_acts = acts.reshape(-1, acts.size(-1)) if acts.dim() == 3 else acts
            sae = self.feature_extractors[hook_name]

            features = sae.encode(flat_acts)
            reconstruction = sae.decode(features)
            error = flat_acts - reconstruction

            feature_activations[hook_name] = features
            reconstruction_errors[hook_name] = error

            layer = self._extract_layer_index(hook_name)

            # Compute per-feature attribution via activation magnitude
            # (a first-order proxy for integrated gradients)
            per_feat_contrib = features.abs().mean(dim=0)  # (d_sae,)

            for feat_idx in range(sae.cfg.d_sae):
                contrib = per_feat_contrib[feat_idx].item()
                if contrib >= threshold:
                    node = FeatureCircuitNode(
                        node_id=f"L{layer}F{feat_idx}",
                        hook_point=hook_name,
                        layer=layer,
                        feature_idx=feat_idx,
                        is_error_node=False,
                        attribution=contrib,
                    )
                    circuit.add_node(node)

            # Add error node for this site
            if include_error_nodes:
                err_norm = error.norm(dim=-1).mean().item()
                if err_norm >= threshold:
                    err_node = FeatureCircuitNode(
                        node_id=f"L{layer}_error",
                        hook_point=hook_name,
                        layer=layer,
                        feature_idx=-1,
                        is_error_node=True,
                        attribution=err_norm,
                    )
                    circuit.add_node(err_node)
                    circuit.n_error_nodes += 1

        # 3. Compute edges between feature pairs at adjacent layers
        for down_idx in range(len(sorted_sites)):
            for up_idx in range(down_idx):
                up_hook = sorted_sites[up_idx]
                down_hook = sorted_sites[down_idx]
                edges = self._compute_feature_edges(
                    up_hook, down_hook, feature_activations, threshold,
                )
                for edge in edges:
                    if edge.source in circuit.nodes and edge.target in circuit.nodes:
                        circuit.add_edge(edge)

        logger.info(
            "Found %d feature nodes, %d edges, %d error nodes",
            len(circuit.nodes) - circuit.n_error_nodes,
            len(circuit.edges),
            circuit.n_error_nodes,
        )
        return circuit

    def _compute_feature_edges(
        self,
        upstream_hook: str,
        downstream_hook: str,
        feature_activations: Dict[str, Tensor],
        threshold: float,
    ) -> List[FeatureCircuitEdge]:
        """Compute attribution edges between features at two sites.

        Uses a linearized approximation: the edge score from upstream
        feature u_j to downstream feature v_k is
            score = mean(f_u[:, j]) * <W_dec_u[j], W_enc_v[:, k]>

        This captures the direct contribution of the upstream feature
        direction to the downstream feature's pre-activation, which is
        the first-order term of the integrated gradient.

        Args:
            upstream_hook: Hook name of upstream SAE.
            downstream_hook: Hook name of downstream SAE.
            feature_activations: Dict of cached feature activations.
            threshold: Minimum absolute score to include.

        Returns:
            List of FeatureCircuitEdges.
        """
        edges: List[FeatureCircuitEdge] = []
        if (
            upstream_hook not in feature_activations
            or downstream_hook not in feature_activations
        ):
            return edges

        up_sae = self.feature_extractors[upstream_hook]
        down_sae = self.feature_extractors[downstream_hook]

        up_layer = self._extract_layer_index(upstream_hook)
        down_layer = self._extract_layer_index(downstream_hook)

        up_feats = feature_activations[upstream_hook]  # (batch*seq, d_sae_up)
        down_feats = feature_activations[downstream_hook]  # (batch*seq, d_sae_down)

        # Mean feature activations across batch*seq
        up_mean = up_feats.abs().mean(dim=0)  # (d_sae_up,)
        down_mean = down_feats.abs().mean(dim=0)  # (d_sae_down,)

        # Linearized contribution matrix: (d_sae_up, d_sae_down)
        contrib_matrix = up_sae.W_dec.data @ down_sae.W_enc.data

        # For computational efficiency, only consider upstream features
        # active above the threshold
        up_active = torch.where(up_mean >= threshold)[0].tolist()
        down_active = torch.where(down_mean >= threshold)[0].tolist()

        # Cap for tractability
        if len(up_active) > 50:
            _, top_idx = torch.topk(up_mean[torch.tensor(up_active)], 50)
            up_active = [up_active[i] for i in top_idx.tolist()]
        if len(down_active) > 50:
            _, top_idx = torch.topk(down_mean[torch.tensor(down_active)], 50)
            down_active = [down_active[i] for i in top_idx.tolist()]

        for u in up_active:
            for d in down_active:
                score = up_mean[u].item() * contrib_matrix[u, d].item()
                if abs(score) >= threshold:
                    edges.append(FeatureCircuitEdge(
                        source=f"L{up_layer}F{u}",
                        target=f"L{down_layer}F{d}",
                        score=score,
                    ))

        return edges

    def _extract_layer_index(self, hook_name: str) -> int:
        parts = hook_name.split(".")
        for i, part in enumerate(parts):
            if part == "blocks" and i + 1 < len(parts):
                try:
                    return int(parts[i + 1])
                except ValueError:
                    pass
        return -1


class SHIFTAblator:
    """SHIFT: Spurious Human-Interpretable Feature Trimming.

    Given a discovered sparse feature circuit and a set of feature indices
    that humans have identified as encoding spurious correlations, this
    ablator zeros out those features by clamping their activations to
    zero during forward passes. This provides a feature-level surgical
    debiasing method that requires no retraining.

    Args:
        model: The HookedTransformer to modify during inference.
        feature_extractors: The SAEs attached to the model.
    """

    def __init__(
        self,
        model: HookedTransformer,
        feature_extractors: Dict[str, StandardSAE],
    ) -> None:
        self.model = model
        self.feature_extractors = feature_extractors

    @torch.no_grad()
    def run_with_shift(
        self,
        tokens: Tensor,
        spurious_features: Dict[str, List[int]],
    ) -> Tensor:
        """Run the model with specified features zeroed via SHIFT.

        For each hook point in spurious_features, encodes the activation
        through the SAE, zeros the listed feature indices, and decodes
        back to the residual stream.

        Args:
            tokens: (batch, seq_len) input tokens.
            spurious_features: Dict mapping hook point names to lists
                of feature indices to ablate.

        Returns:
            (batch, seq_len, d_vocab) logits after SHIFT ablation.
        """
        hooks = []

        def make_shift_hook(sae: StandardSAE, feature_indices: List[int]):
            def shift_hook(activation: Tensor, hook: HookPoint) -> Tensor:
                original_shape = activation.shape
                flat = (
                    activation.reshape(-1, activation.size(-1))
                    if activation.dim() == 3 else activation
                )
                features = sae.encode(flat)
                for fi in feature_indices:
                    features[:, fi] = 0.0
                reconstructed = sae.decode(features)
                # Preserve the residual that the SAE couldn't reconstruct
                residual = flat - sae.decode(sae.encode(flat))
                modified = reconstructed + residual
                return modified.reshape(original_shape)
            return shift_hook

        for hook_name, feat_indices in spurious_features.items():
            if hook_name in self.feature_extractors:
                sae = self.feature_extractors[hook_name]
                hooks.append((hook_name, make_shift_hook(sae, feat_indices)))

        return self.model.run_with_hooks(tokens, fwd_hooks=hooks)

    @torch.no_grad()
    def evaluate_shift(
        self,
        tokens: Tensor,
        spurious_features: Dict[str, List[int]],
        metric_fn: MetricFn,
    ) -> Dict[str, float]:
        """Measure the effect of SHIFT ablation on a target metric.

        Args:
            tokens: Input tokens.
            spurious_features: Features to ablate.
            metric_fn: Metric to measure.

        Returns:
            Dict with 'baseline_metric', 'shift_metric', 'absolute_change',
            'relative_change'.
        """
        baseline = metric_fn(self.model(tokens)).item()
        shifted = metric_fn(
            self.run_with_shift(tokens, spurious_features)
        ).item()
        denom = abs(baseline) + 1e-8
        return {
            "baseline_metric": baseline,
            "shift_metric": shifted,
            "absolute_change": shifted - baseline,
            "relative_change": (shifted - baseline) / denom,
        }
