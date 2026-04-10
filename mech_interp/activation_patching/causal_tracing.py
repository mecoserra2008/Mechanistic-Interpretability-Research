"""Causal tracing: systematic localization of factual knowledge.

Causal tracing identifies which components of a transformer are causally
responsible for a specific behavior (e.g., recalling a factual association)
by systematically corrupting the input and then restoring clean activations
at individual hook points to measure how much of the original behavior is
recovered.

The procedure:
    1. Run the model on clean input and compute a clean metric (e.g., correct
       token probability).
    2. Apply a corruption function (e.g., noise injection to embeddings) and
       compute a corrupted metric.
    3. For each hook point of interest, run the corrupted input but restore
       the clean activation at that hook, measuring how much of the clean
       metric is recovered.
    4. Report the fraction of metric recovered for each hook point.

This technique was introduced for localizing factual associations in GPT
and has become a standard tool for understanding information flow.

References:
    Meng et al., "Locating and Editing Factual Associations in GPT" (2022)
    Meng et al., "Mass-Editing Memory in a Transformer" (2023)
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint
from mech_interp.utils.activations import ActivationCache


# Type alias for metric functions: take logits and return a scalar
MetricFn = Callable[[Tensor], Tensor]

# Type alias for corruption functions: take tokens and return corrupted tokens
CorruptFn = Callable[[Tensor], Tensor]


def causal_trace(
    model: HookedTransformer,
    tokens: Tensor,
    corrupt_fn: CorruptFn,
    hook_names: List[str],
    metric_fn: MetricFn,
) -> Dict[str, float]:
    """Systematic causal tracing across hook points.

    This implements the causal tracing procedure from Meng et al. (2022):
        1. Run the clean forward pass to obtain the clean metric.
        2. Apply corrupt_fn to produce corrupted tokens, then run the
           corrupted forward pass to obtain the corrupted metric.
        3. For each hook_name in hook_names: run the corrupted tokens
           through the model while restoring the clean activation at that
           specific hook point. Measure the resulting metric.
        4. Return the fraction of metric recovered for each hook point,
           computed as (restored_metric - corrupt_metric) /
           (clean_metric - corrupt_metric).

    A value of 1.0 means that restoring the clean activation at that hook
    fully recovers the clean behavior. A value of 0.0 means no recovery.
    Values can exceed 1.0 or be negative in edge cases.

    Args:
        model: A HookedTransformer model.
        tokens: Token IDs for the clean input. Shape: (batch, seq_len).
        corrupt_fn: A function that takes clean tokens and returns corrupted
            tokens of the same shape. This typically adds noise to the
            embedding layer, shuffles subject tokens, or replaces them.
        hook_names: List of hook point names at which to test restoration.
            Each name must match one of model.hook_point_names().
        metric_fn: Function that takes logits of shape
            (batch, seq_len, d_vocab) and returns a scalar metric. This is
            typically the probability or logit of the correct next token.

    Returns:
        Dictionary mapping each hook_name to the fraction of the clean
        metric recovered when the clean activation is restored at that
        hook point. Computed as:
            (restored_metric - corrupt_metric) / (clean_metric - corrupt_metric)

    Example:
        >>> def correct_token_prob(logits):
        ...     probs = logits[0, -1].softmax(dim=-1)
        ...     return probs[correct_token_id]
        >>> def add_noise(tokens):
        ...     # Corrupt by replacing subject tokens with random tokens
        ...     corrupted = tokens.clone()
        ...     corrupted[0, 3:6] = torch.randint(0, vocab_size, (3,))
        ...     return corrupted
        >>> hook_names = [f"blocks.{i}.hook_resid_post" for i in range(n_layers)]
        >>> results = causal_trace(model, tokens, add_noise, hook_names, correct_token_prob)
        >>> # results["blocks.5.hook_resid_post"] = 0.85 means 85% of metric recovered

    Reference:
        Meng et al., "Locating and Editing Factual Associations in GPT" (2022),
        Section 3: Causal Tracing.
    """
    # Step 1: Run clean forward pass and cache all needed activations
    clean_logits, clean_cache = model.run_with_cache(
        tokens,
        names_filter=lambda name: name in hook_names,
    )
    clean_metric = metric_fn(clean_logits).item()

    # Step 2: Run corrupted forward pass
    corrupt_tokens = corrupt_fn(tokens)
    corrupt_logits = model(corrupt_tokens)
    corrupt_metric = metric_fn(corrupt_logits).item()

    # Compute the total effect (denominator for normalization)
    total_effect = clean_metric - corrupt_metric

    # Step 3: For each hook, restore clean activation and measure recovery
    results: Dict[str, float] = {}

    for hook_name in hook_names:
        clean_activation = clean_cache[hook_name]

        def restore_hook(
            activation: Tensor,
            hook_point: HookPoint,
            _clean_act: Tensor = clean_activation,
        ) -> Tensor:
            """Replace the corrupted activation with the clean one."""
            return _clean_act

        restored_logits = model.run_with_hooks(
            corrupt_tokens,
            fwd_hooks=[(hook_name, restore_hook)],
        )
        restored_metric = metric_fn(restored_logits).item()

        # Step 4: Compute fraction of metric recovered
        if abs(total_effect) < 1e-10:
            # If clean and corrupt metrics are essentially the same,
            # the corruption had no effect so recovery is undefined.
            # Default to 0.0 to indicate no meaningful recovery.
            results[hook_name] = 0.0
        else:
            results[hook_name] = (restored_metric - corrupt_metric) / total_effect

    return results
