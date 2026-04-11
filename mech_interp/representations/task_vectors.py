"""Task vectors: residual stream task representations.

Hendel et al. (EMNLP 2023) showed that in-context learning can be
decomposed into two phases:
1. Learning phase: few-shot examples condense into a "task vector" in
   the residual stream at a specific layer.
2. Application phase: the task vector is applied to the query.

Unlike function vectors (Todd et al.), task vectors are extracted from
the residual stream (not individual attention heads) at a single
intermediate layer. This produces a simpler, more direct task representation.

The extraction procedure:
1. Run the model on a few-shot prompt
2. Cache the residual stream at the "task position" (typically the
   final separator token before the query)
3. At inference time, inject this cached vector at the same position
   in a zero-shot prompt

Reference:
    Hendel et al., "In-Context Learning Creates Task Vectors"
    (EMNLP 2023) - https://arxiv.org/abs/2310.15916
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint


@dataclass
class TaskVector:
    """A task vector extracted from the residual stream.

    Attributes:
        vector: (d_model,) task vector.
        layer: Layer at which the vector was extracted.
        task_name: Optional task identifier.
        source_position: Position in the prompt where it was cached.
    """

    vector: Tensor
    layer: int
    task_name: str = ""
    source_position: int = -1


class TaskVectorExtractor:
    """Extract and apply task vectors from residual stream caches.

    Args:
        model: HookedTransformer.
        extraction_layer: Layer at which to extract/inject task vectors.
            Middle layers typically work best.
    """

    def __init__(
        self,
        model: HookedTransformer,
        extraction_layer: Optional[int] = None,
    ) -> None:
        self.model = model
        if extraction_layer is None:
            extraction_layer = model.cfg.n_layers // 2
        self.extraction_layer = extraction_layer

    @torch.no_grad()
    def extract(
        self,
        fewshot_tokens: Tensor,
        position: int = -1,
        task_name: str = "",
    ) -> TaskVector:
        """Extract a task vector from a few-shot prompt.

        Args:
            fewshot_tokens: (n_prompts, seq_len) few-shot prompt tokens.
                Will be averaged across the batch.
            position: Position in the sequence to extract from (-1 = last).
            task_name: Optional task identifier.

        Returns:
            TaskVector containing the extracted vector.
        """
        hook_name = f"blocks.{self.extraction_layer}.hook_resid_post"
        _, cache = self.model.run_with_cache(fewshot_tokens)

        if hook_name not in cache:
            raise KeyError(f"Hook point {hook_name!r} not in cache")

        acts = cache[hook_name]
        # Shape: (batch, seq_len, d_model)
        if acts.dim() != 3:
            raise ValueError(f"Expected 3D activations, got {acts.shape}")

        pos = position if position >= 0 else acts.size(1) + position
        vector = acts[:, pos, :].mean(dim=0)

        return TaskVector(
            vector=vector,
            layer=self.extraction_layer,
            task_name=task_name,
            source_position=pos,
        )

    @torch.no_grad()
    def inject(
        self,
        tokens: Tensor,
        task_vector: TaskVector,
        position: int = -1,
        coefficient: float = 1.0,
    ) -> Tensor:
        """Inject a task vector into a zero-shot forward pass.

        Args:
            tokens: (batch, seq_len) zero-shot tokens.
            task_vector: Previously extracted task vector.
            position: Sequence position to inject at.
            coefficient: Scaling coefficient.

        Returns:
            (batch, seq_len, d_vocab) logits after injection.
        """
        hook_name = f"blocks.{task_vector.layer}.hook_resid_post"
        tv = task_vector.vector * coefficient

        def inject_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            patched = activation.clone()
            pos = position if position >= 0 else patched.size(1) + position
            patched[:, pos, :] = patched[:, pos, :] + tv.to(patched.device)
            return patched

        return self.model.run_with_hooks(
            tokens, fwd_hooks=[(hook_name, inject_hook)],
        )

    @torch.no_grad()
    def sweep_extraction_layer(
        self,
        fewshot_tokens: Tensor,
        eval_tokens: Tensor,
        metric_fn,
    ) -> Dict[int, float]:
        """Sweep across layers to find the best extraction layer.

        Extracts a task vector at each layer, injects it into eval
        tokens at the same layer, and measures the metric. Useful for
        identifying which layer carries the task representation most
        strongly.

        Args:
            fewshot_tokens: Few-shot prompts for extraction.
            eval_tokens: Zero-shot prompts for evaluation.
            metric_fn: Metric on logits.

        Returns:
            Dict mapping layer index -> metric score.
        """
        original_layer = self.extraction_layer
        scores: Dict[int, float] = {}
        for l in range(self.model.cfg.n_layers):
            self.extraction_layer = l
            tv = self.extract(fewshot_tokens, task_name=f"layer_{l}")
            injected_logits = self.inject(eval_tokens, tv)
            scores[l] = metric_fn(injected_logits).item()
        self.extraction_layer = original_layer
        return scores
