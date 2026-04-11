"""Function vectors: compact task representations from attention heads.

Todd et al. (ICLR 2024) discovered that in-context learning tasks are
represented by specific attention heads whose *output on the final
position* of a few-shot prompt encodes the task itself. The sum of
these outputs across tagged heads is a "function vector" that can be
injected into a zero-shot prompt to execute the task without examples.

The extraction procedure:
1. Build a set of few-shot prompts for the target task
2. For each prompt, cache attention head outputs at the final position
3. Score each head by its causal indirect effect (CIE) on task accuracy
4. Average the top-scoring heads' outputs into the function vector

Application: add the function vector to the residual stream of a zero-
shot prompt -> the model executes the task as if it had seen examples.

Reference:
    Todd et al., "Function Vectors in Large Language Models"
    (ICLR 2024) - https://arxiv.org/abs/2310.15213
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import logging

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint

logger = logging.getLogger(__name__)


@dataclass
class FunctionVector:
    """A compact vector representation of an in-context learning task.

    Attributes:
        vector: (d_model,) function vector.
        contributing_heads: List of (layer, head_idx) pairs that
            contribute to the vector.
        head_scores: CIE scores for each contributing head.
        task_name: Optional task identifier.
        injection_layer: Recommended layer to inject at.
    """

    vector: Tensor
    contributing_heads: List[Tuple[int, int]] = field(default_factory=list)
    head_scores: Dict[Tuple[int, int], float] = field(default_factory=dict)
    task_name: str = ""
    injection_layer: int = -1


class FunctionVectorExtractor:
    """Extract function vectors from attention head outputs.

    Uses causal indirect effect (CIE) scoring: for each head, measure
    how much swapping its output from a correct few-shot prompt to a
    corrupted (shuffled-label) prompt changes the final token prediction.

    Args:
        model: HookedTransformer with attention hooks.
        top_k_heads: Number of highest-CIE heads to average into
            the function vector.
    """

    def __init__(
        self,
        model: HookedTransformer,
        top_k_heads: int = 10,
    ) -> None:
        self.model = model
        self.top_k_heads = top_k_heads

    @torch.no_grad()
    def extract(
        self,
        fewshot_tokens: Tensor,
        corrupted_tokens: Tensor,
        metric_fn: Callable[[Tensor], Tensor],
        task_name: str = "",
    ) -> FunctionVector:
        """Extract a function vector for the task.

        Args:
            fewshot_tokens: (n_prompts, seq_len) few-shot prompts that
                correctly execute the task.
            corrupted_tokens: (n_prompts, seq_len) corrupted prompts
                (e.g., labels shuffled) that do not execute the task.
            metric_fn: Metric function mapping logits to task success
                score (higher = better).
            task_name: Optional identifier.

        Returns:
            FunctionVector with the extracted vector and head scores.
        """
        # 1. Cache attention head outputs at the final position for
        #    the few-shot prompts
        _, fewshot_cache = self.model.run_with_cache(fewshot_tokens)
        _, corrupt_cache = self.model.run_with_cache(corrupted_tokens)

        n_layers = self.model.cfg.n_layers
        n_heads = self.model.cfg.n_heads

        # 2. Baseline metrics
        fewshot_logits = self.model(fewshot_tokens)
        baseline_metric = metric_fn(fewshot_logits).item()

        # 3. Score each head via CIE (patching its output from corrupt)
        head_scores: Dict[Tuple[int, int], float] = {}
        head_outputs: Dict[Tuple[int, int], Tensor] = {}

        for layer in range(n_layers):
            hook_name = f"blocks.{layer}.attn.hook_result"
            if hook_name not in fewshot_cache:
                continue

            # Attention hook_result shape: (batch, seq_len, n_heads, d_head)
            fewshot_result = fewshot_cache[hook_name]
            corrupt_result = corrupt_cache[hook_name]

            if fewshot_result.dim() != 4:
                continue

            for head in range(n_heads):
                # Extract this head's output at the final position
                head_out = fewshot_result[:, -1, head, :].mean(dim=0)
                head_outputs[(layer, head)] = head_out

                # CIE: replace this head with corrupt version, measure drop
                def make_patch_hook(l: int, h: int, cor: Tensor):
                    def hook_fn(act: Tensor, hook: HookPoint) -> Tensor:
                        patched = act.clone()
                        patched[:, :, h, :] = cor[:, :, h, :]
                        return patched
                    return hook_fn

                patched_logits = self.model.run_with_hooks(
                    fewshot_tokens,
                    fwd_hooks=[(
                        hook_name,
                        make_patch_hook(layer, head, corrupt_result),
                    )],
                )
                patched_metric = metric_fn(patched_logits).item()
                cie = baseline_metric - patched_metric
                head_scores[(layer, head)] = cie

        # 4. Select top-k heads by absolute CIE
        sorted_heads = sorted(
            head_scores.items(), key=lambda kv: abs(kv[1]), reverse=True,
        )
        top = sorted_heads[:self.top_k_heads]

        # 5. Sum their head outputs (in residual stream space) into
        #    the function vector
        d_model = self.model.cfg.d_model
        fv = torch.zeros(d_model, device=fewshot_tokens.device)

        for (layer, head), score in top:
            head_out = head_outputs[(layer, head)]
            # Head output may be (d_head,); project to d_model via W_O
            if head_out.numel() != d_model:
                # Use the head's W_O to project to residual stream
                block = self.model.blocks[layer]
                W_O = block.attn.W_O  # shape may be (n_heads, d_head, d_model)
                if W_O.dim() == 3:
                    fv = fv + head_out @ W_O[head]
                else:
                    fv = fv + head_out
            else:
                fv = fv + head_out

        contributing = [h for h, _ in top]
        injection_layer = int(max(l for (l, _), _ in top)) if top else 0

        return FunctionVector(
            vector=fv,
            contributing_heads=contributing,
            head_scores={h: s for h, s in top},
            task_name=task_name,
            injection_layer=injection_layer,
        )

    @torch.no_grad()
    def inject(
        self,
        tokens: Tensor,
        function_vector: FunctionVector,
        coefficient: float = 1.0,
        layer: Optional[int] = None,
    ) -> Tensor:
        """Inject the function vector into a zero-shot forward pass.

        Args:
            tokens: (batch, seq_len) zero-shot tokens.
            function_vector: Previously extracted function vector.
            coefficient: Scaling coefficient.
            layer: Layer to inject at (defaults to function_vector.injection_layer).

        Returns:
            (batch, seq_len, d_vocab) logits with the function vector injected.
        """
        l = layer if layer is not None else function_vector.injection_layer
        hook_name = f"blocks.{l}.hook_resid_post"
        fv = function_vector.vector

        def add_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            return activation + coefficient * fv.to(activation.device)

        return self.model.run_with_hooks(
            tokens, fwd_hooks=[(hook_name, add_hook)],
        )
