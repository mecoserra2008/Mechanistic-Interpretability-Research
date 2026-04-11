"""Feature formation tracking across training checkpoints.

Tracks when specific SAE features become stable during training, which
reveals the *order* in which a model learns concepts. This is a
developmental interpretability tool: it answers "which features formed
first, and in what order?"

Procedure:
1. At each checkpoint, compute SAE feature activations on a fixed
   probe dataset
2. Compare feature directions across adjacent checkpoints via cosine
   similarity
3. A feature is "formed" at the first checkpoint where its direction
   stabilizes (similarity to future checkpoints exceeds a threshold)
4. The sequence of formation events reveals learning curriculum

Reference:
    Chen et al., "Sudden Drops in the Loss: Syntax Acquisition, Phase
    Transitions, and Simplicity Bias in MLMs" (NeurIPS 2023)
    Hoogland et al., "The Developmental Landscape of In-Context
    Learning" (2024) - Timaeus
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import logging

import torch
from torch import Tensor

logger = logging.getLogger(__name__)


@dataclass
class FormationEvent:
    """A feature formation event during training.

    Attributes:
        feature_idx: SAE feature index.
        formation_step: First checkpoint where the feature stabilizes.
        stability_score: Cosine similarity that triggered formation.
        direction: (d_model,) feature direction at formation.
    """

    feature_idx: int
    formation_step: int
    stability_score: float
    direction: Tensor


class FeatureFormationTracker:
    """Track feature formation across a sequence of SAE checkpoints.

    Args:
        stability_threshold: Minimum cosine similarity for a feature
            to be considered "formed".
        window_size: How many future checkpoints a feature must remain
            stable for to count as formed.
    """

    def __init__(
        self,
        stability_threshold: float = 0.9,
        window_size: int = 2,
    ) -> None:
        self.stability_threshold = stability_threshold
        self.window_size = window_size

    @torch.no_grad()
    def track(
        self,
        decoder_checkpoints: List[Tensor],
    ) -> List[FormationEvent]:
        """Analyze a sequence of SAE decoder checkpoints.

        Args:
            decoder_checkpoints: List of (d_sae, d_model) decoder
                weight tensors from successive training checkpoints.

        Returns:
            List of FormationEvents, one per formed feature.
        """
        n_checkpoints = len(decoder_checkpoints)
        if n_checkpoints < 2:
            return []

        d_sae = decoder_checkpoints[0].size(0)
        formation_events: List[FormationEvent] = []
        formed_set: set = set()

        for t in range(n_checkpoints - self.window_size):
            current = decoder_checkpoints[t]
            # Cosine similarity to each future checkpoint in window
            min_sim = torch.full((d_sae,), float("inf"))

            for dt in range(1, self.window_size + 1):
                if t + dt >= n_checkpoints:
                    continue
                future = decoder_checkpoints[t + dt]
                sim = self._cosine_similarity(current, future)
                min_sim = torch.minimum(min_sim, sim)

            # Mark features that are stable and not yet formed
            for idx in range(d_sae):
                if idx in formed_set:
                    continue
                score = min_sim[idx].item()
                if score >= self.stability_threshold:
                    formed_set.add(idx)
                    formation_events.append(FormationEvent(
                        feature_idx=idx,
                        formation_step=t,
                        stability_score=score,
                        direction=current[idx].clone(),
                    ))

        formation_events.sort(key=lambda e: e.formation_step)
        return formation_events

    def _cosine_similarity(
        self, a: Tensor, b: Tensor,
    ) -> Tensor:
        """Per-row cosine similarity between two (d_sae, d_model) matrices."""
        a_norm = a / (a.norm(dim=-1, keepdim=True) + 1e-8)
        b_norm = b / (b.norm(dim=-1, keepdim=True) + 1e-8)
        return (a_norm * b_norm).sum(dim=-1)

    def compute_formation_rate(
        self,
        decoder_checkpoints: List[Tensor],
    ) -> List[int]:
        """Count how many features form at each training step.

        Returns:
            List of per-step formation counts, same length as
            decoder_checkpoints - window_size.
        """
        events = self.track(decoder_checkpoints)
        n = len(decoder_checkpoints)
        counts = [0] * n
        for event in events:
            counts[event.formation_step] += 1
        return counts

    def compute_feature_lifetimes(
        self,
        decoder_checkpoints: List[Tensor],
    ) -> Dict[int, Tuple[int, int]]:
        """Compute (formation_step, last_stable_step) per feature.

        Returns:
            Dict mapping feature index to (birth, death) tuples.
            death = len(checkpoints) if the feature remains stable.
        """
        n = len(decoder_checkpoints)
        events = self.track(decoder_checkpoints)
        lifetimes: Dict[int, Tuple[int, int]] = {}

        for event in events:
            # Check stability from formation onwards
            idx = event.feature_idx
            birth = event.formation_step
            current = decoder_checkpoints[birth][idx]
            death = n
            for t in range(birth + 1, n):
                future = decoder_checkpoints[t][idx]
                sim = (
                    current @ future / (
                        (current.norm() + 1e-8) * (future.norm() + 1e-8)
                    )
                ).item()
                if sim < self.stability_threshold:
                    death = t
                    break
                current = future
            lifetimes[idx] = (birth, death)

        return lifetimes
