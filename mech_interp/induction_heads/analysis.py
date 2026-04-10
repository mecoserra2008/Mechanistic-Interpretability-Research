"""Induction circuit analysis.

Analyzes the complete induction circuit by identifying both the previous-token
heads (layer L) and induction heads (layer L+1), and mapping their composition
through the residual stream.

Reference:
    "In-context Learning and Induction Heads" (Olsson et al., 2022)
    "A Mathematical Framework for Transformer Circuits" (Elhage et al., 2021)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mech_interp.induction_heads.detection import detect_induction_heads, detect_previous_token_heads


@dataclass
class InductionCircuit:
    """Represents a discovered induction circuit.

    An induction circuit consists of:
    - Previous token heads: attend from position i+1 to position i
    - Induction heads: use QK composition with previous token heads to
      attend to the token after a matching pattern
    - Composition scores between head pairs
    """
    previous_token_heads: List[Tuple[int, int, float]] = field(default_factory=list)
    induction_heads: List[Tuple[int, int, float]] = field(default_factory=list)
    composition_scores: Dict[Tuple[Tuple[int, int], Tuple[int, int]], float] = field(default_factory=dict)

    def get_strongest_circuit(self) -> Optional[Dict]:
        """Get the strongest previous_token -> induction head pair."""
        if not self.composition_scores:
            return None
        best_pair = max(self.composition_scores, key=self.composition_scores.get)
        return {
            "previous_token_head": best_pair[0],
            "induction_head": best_pair[1],
            "composition_score": self.composition_scores[best_pair],
        }

    def summary(self) -> str:
        """Generate a human-readable summary of the circuit."""
        lines = ["Induction Circuit Analysis", "=" * 40]

        lines.append(f"\nPrevious Token Heads ({len(self.previous_token_heads)}):")
        for layer, head, score in self.previous_token_heads:
            lines.append(f"  L{layer}H{head}: score={score:.3f}")

        lines.append(f"\nInduction Heads ({len(self.induction_heads)}):")
        for layer, head, score in self.induction_heads:
            lines.append(f"  L{layer}H{head}: score={score:.3f}")

        if self.composition_scores:
            lines.append("\nTop Compositions:")
            sorted_scores = sorted(self.composition_scores.items(), key=lambda x: -x[1])
            for (prev, ind), score in sorted_scores[:5]:
                lines.append(f"  L{prev[0]}H{prev[1]} -> L{ind[0]}H{ind[1]}: {score:.3f}")

        return "\n".join(lines)


def analyze_induction_circuit(
    model,
    seq_len: int = 50,
    n_samples: int = 10,
    induction_threshold: float = 0.4,
    prev_token_threshold: float = 0.4,
) -> InductionCircuit:
    """Analyze the complete induction circuit in a model.

    1. Detect induction heads (high induction score on repeated sequences)
    2. Detect previous token heads (high attention to position i-1)
    3. Compute QK composition scores between previous token and induction heads
    4. Map the complete circuit

    Args:
        model: HookedTransformer model.
        seq_len: Sequence length for testing.
        n_samples: Number of test sequences.
        induction_threshold: Score threshold for induction heads.
        prev_token_threshold: Score threshold for previous token heads.

    Returns:
        InductionCircuit describing the discovered circuit.
    """
    # Detect both types of heads
    induction_heads = detect_induction_heads(
        model, seq_len=seq_len, n_samples=n_samples, threshold=induction_threshold
    )
    prev_token_heads = detect_previous_token_heads(
        model, seq_len=seq_len, n_samples=n_samples, threshold=prev_token_threshold
    )

    circuit = InductionCircuit(
        previous_token_heads=prev_token_heads,
        induction_heads=induction_heads,
    )

    # Compute QK composition scores between prev_token and induction heads
    for pt_layer, pt_head, pt_score in prev_token_heads:
        for ind_layer, ind_head, ind_score in induction_heads:
            # Induction heads must be in later layers than previous token heads
            if ind_layer <= pt_layer:
                continue

            score = _compute_qk_composition(
                model, pt_layer, pt_head, ind_layer, ind_head
            )
            circuit.composition_scores[
                ((pt_layer, pt_head), (ind_layer, ind_head))
            ] = score

    return circuit


def _compute_qk_composition(
    model,
    prev_layer: int,
    prev_head: int,
    ind_layer: int,
    ind_head: int,
) -> float:
    """Compute QK composition score between a previous-token head and induction head.

    The composition is measured by the Frobenius norm of:
        W_Q[ind] @ W_OV[prev] @ W_K[ind]^T

    This measures how much the induction head's query-key matching is influenced
    by the output of the previous token head.

    Args:
        model: HookedTransformer model.
        prev_layer, prev_head: Previous token head location.
        ind_layer, ind_head: Induction head location.

    Returns:
        Composition score (higher = stronger composition).
    """
    # Previous token head's OV circuit
    W_V_prev = model.blocks[prev_layer].attn.W_V[:, prev_head, :]  # (d_model, d_head)
    W_O_prev = model.blocks[prev_layer].attn.W_O[prev_head, :, :]  # (d_head, d_model)
    W_OV = W_V_prev @ W_O_prev  # (d_model, d_model)

    # Induction head's QK circuit
    W_Q = model.blocks[ind_layer].attn.W_Q[:, ind_head, :]  # (d_model, d_head)
    W_K = model.blocks[ind_layer].attn.W_K[:, ind_head, :]  # (d_model, d_head)

    # Composition: W_Q^T @ W_OV @ W_K
    composition = W_Q.T @ W_OV @ W_K  # (d_head, d_head)

    # Score is Frobenius norm normalized by dimensions
    score = composition.norm().item() / (composition.numel() ** 0.5)
    return score
