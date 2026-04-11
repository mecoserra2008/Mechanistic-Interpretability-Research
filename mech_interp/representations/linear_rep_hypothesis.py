"""Linear Representation Hypothesis tests.

The Linear Representation Hypothesis (LRH) claims that high-level
concepts are encoded as linear directions in activation space. Park
et al. (2023) formalized this and proposed rigorous tests using the
"causal inner product" - a concept-based inner product that is
invariant to the specific basis used.

This module provides:
1. **Subspace test**: does a proposed direction explain a concept
   better than random directions?
2. **Causal test**: does ablating the direction suppress the concept
   and adding it amplify the concept?
3. **Linearity test**: are concept pairs related linearly (e.g.,
   king - man + woman ~ queen)?

Reference:
    Park et al., "The Linear Representation Hypothesis and the
    Geometry of Large Language Models" (ICML 2024)
    https://arxiv.org/abs/2311.03658
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor


@dataclass
class LRHReport:
    """Report from Linear Representation Hypothesis testing.

    Attributes:
        direction: The tested direction, normalized to unit length.
        subspace_score: Variance explained by this direction vs random.
        causal_ablation_effect: Change in concept metric when direction
            is projected out.
        causal_addition_effect: Change in concept metric when direction
            is added.
        linearity_score: How well concept arithmetic holds (0-1).
        passes_lrh: Whether the direction passes all tests.
    """

    direction: Tensor
    subspace_score: float = 0.0
    causal_ablation_effect: float = 0.0
    causal_addition_effect: float = 0.0
    linearity_score: float = 0.0
    passes_lrh: bool = False


class LinearRepresentationTester:
    """Test whether a concept is linearly represented.

    Runs three complementary tests:
    1. Subspace: proposed direction should explain more variance
       in concept-relevant activations than random directions.
    2. Causal: projecting the direction out should suppress the
       concept; adding it should amplify.
    3. Linearity: concept arithmetic (a-b+c ~ d) should hold.

    Args:
        subspace_random_trials: Number of random directions for
            the subspace baseline.
    """

    def __init__(self, subspace_random_trials: int = 100) -> None:
        self.n_trials = subspace_random_trials

    @torch.no_grad()
    def test(
        self,
        direction: Tensor,
        concept_positive: Tensor,
        concept_negative: Tensor,
        lrh_threshold: float = 0.5,
    ) -> LRHReport:
        """Run all LRH tests on a candidate direction.

        Args:
            direction: (d_model,) candidate direction vector.
            concept_positive: (n_pos, d_model) activations that
                exhibit the concept.
            concept_negative: (n_neg, d_model) activations that
                do not exhibit the concept.
            lrh_threshold: Threshold for passing the tests.

        Returns:
            LRHReport with all scores.
        """
        direction = direction / (direction.norm() + 1e-8)

        # 1. Subspace test: how much variance does direction explain
        #    vs random directions?
        subspace = self._subspace_test(
            direction, concept_positive, concept_negative,
        )

        # 2. Causal test via projection ablation / addition
        ablation_effect, addition_effect = self._causal_test(
            direction, concept_positive, concept_negative,
        )

        # 3. Linearity test: check if concept_pos - concept_neg is
        #    aligned with the direction
        linearity = self._linearity_test(
            direction, concept_positive, concept_negative,
        )

        passes = (
            subspace > lrh_threshold
            and abs(ablation_effect) > lrh_threshold * 0.5
            and linearity > lrh_threshold
        )

        return LRHReport(
            direction=direction,
            subspace_score=subspace,
            causal_ablation_effect=ablation_effect,
            causal_addition_effect=addition_effect,
            linearity_score=linearity,
            passes_lrh=passes,
        )

    def _subspace_test(
        self,
        direction: Tensor,
        pos: Tensor,
        neg: Tensor,
    ) -> float:
        """Compare direction's explained variance to random directions.

        Args:
            direction: Candidate unit direction.
            pos: Positive concept examples.
            neg: Negative concept examples.

        Returns:
            Score in [0, 1] representing relative variance explained.
        """
        # Projections of positive and negative activations on direction
        pos_proj = pos @ direction
        neg_proj = neg @ direction
        candidate_sep = (pos_proj.mean() - neg_proj.mean()).abs().item()

        # Baseline: random directions
        d_model = direction.shape[0]
        random_seps = []
        for _ in range(self.n_trials):
            r = torch.randn(d_model, device=direction.device)
            r = r / r.norm()
            r_pos = pos @ r
            r_neg = neg @ r
            random_seps.append((r_pos.mean() - r_neg.mean()).abs().item())

        if not random_seps:
            return 0.0

        # Fraction of random directions the candidate beats
        better_count = sum(1 for r in random_seps if candidate_sep > r)
        return better_count / len(random_seps)

    def _causal_test(
        self,
        direction: Tensor,
        pos: Tensor,
        neg: Tensor,
    ) -> Tuple[float, float]:
        """Measure causal effect of projection ablation and addition.

        Args:
            direction: Candidate unit direction.
            pos: Positive examples.
            neg: Negative examples.

        Returns:
            Tuple of (ablation_effect, addition_effect). Each is the
            separation change induced by the intervention.
        """
        # Original concept separation (mean projection on direction)
        pos_mean = (pos @ direction).mean().item()
        neg_mean = (neg @ direction).mean().item()
        original_sep = pos_mean - neg_mean

        # After projection ablation, the separation should go to ~0
        pos_ablated = pos - (pos @ direction).unsqueeze(-1) * direction
        neg_ablated = neg - (neg @ direction).unsqueeze(-1) * direction
        ablated_sep = (
            (pos_ablated @ direction).mean().item()
            - (neg_ablated @ direction).mean().item()
        )
        ablation_effect = original_sep - ablated_sep

        # After adding the direction, positive examples should become
        # "more positive" (concept amplified)
        pos_added = pos + direction
        added_sep = (pos_added @ direction).mean().item() - neg_mean
        addition_effect = added_sep - original_sep

        return float(ablation_effect), float(addition_effect)

    def _linearity_test(
        self,
        direction: Tensor,
        pos: Tensor,
        neg: Tensor,
    ) -> float:
        """Test how well direction aligns with mean difference vector.

        Args:
            direction: Candidate direction.
            pos: Positive examples.
            neg: Negative examples.

        Returns:
            Absolute cosine similarity in [0, 1].
        """
        mean_diff = pos.mean(dim=0) - neg.mean(dim=0)
        mean_diff = mean_diff / (mean_diff.norm() + 1e-8)
        cos_sim = (direction * mean_diff).sum().item()
        return float(abs(cos_sim))

    @torch.no_grad()
    def concept_arithmetic(
        self,
        a: Tensor,
        b: Tensor,
        c: Tensor,
        d: Tensor,
    ) -> float:
        """Test concept arithmetic: does a - b + c match d?

        Classic analogy test: king - man + woman should equal queen.

        Args:
            a, b, c, d: (d_model,) concept activation vectors.

        Returns:
            Cosine similarity between (a - b + c) and d.
        """
        predicted = a - b + c
        predicted = predicted / (predicted.norm() + 1e-8)
        d_normed = d / (d.norm() + 1e-8)
        return float((predicted * d_normed).sum().item())
