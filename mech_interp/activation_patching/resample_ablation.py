"""Resample ablation: measuring component importance via activation replacement.

Ablation methods measure how important a model component is by replacing its
activation with a counterfactual value and measuring the effect on model
output. Different ablation strategies provide different null hypotheses:

- **Zero ablation**: Replace with zeros. Tests whether the component contributes
  any signal at all. Simple but can be misleading since zero may not be a
  natural activation value.

- **Mean ablation**: Replace with the mean activation across a dataset. Tests
  whether the component contributes information beyond its average behavior.
  More principled than zero ablation for components with large mean activations.

- **Resample ablation**: Replace with activations drawn from other inputs in
  the dataset. Tests whether the component carries input-specific information.
  Most principled for understanding component specialization, as the replacement
  values come from the natural activation distribution.

References:
    Chan et al., "Causal Scrubbing: a method for rigorously testing
    interpretability hypotheses" (2022)
    Conmy et al., "Towards Automated Circuit Discovery for Mechanistic
    Interpretability" (2023)
    Heimersheim & Janiak, "How to use and interpret activation patching" (2023)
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


def resample_ablation(
    model: HookedTransformer,
    tokens: Tensor,
    hook_name: str,
    metric_fn: MetricFn,
    n_samples: int = 10,
) -> float:
    """Ablate a component by replacing with resampled activations.

    Resample ablation measures how much a component contributes input-specific
    information by replacing its activation with activations from other
    randomly sampled inputs. The procedure:
        1. Run the model on the original tokens to get the baseline metric.
        2. For each of n_samples random permutations, generate a resampled
           input by randomly shuffling the batch dimension of the tokens.
        3. Cache the activation at hook_name for each resampled input.
        4. Run the original tokens with the activation at hook_name replaced
           by the resampled activation, and compute the metric.
        5. Return the average metric change across all resampling iterations.

    A large negative effect indicates the component carries important
    input-specific information. A near-zero effect suggests the component's
    behavior is not specialized to the input.

    Args:
        model: A HookedTransformer model.
        tokens: Token IDs for the input to ablate. Shape: (batch, seq_len).
        hook_name: Name of the hook point to ablate. Must match one of
            model.hook_point_names().
        metric_fn: Function that takes logits of shape
            (batch, seq_len, d_vocab) and returns a scalar metric.
        n_samples: Number of resampled inputs to average over. Higher values
            give more stable estimates but take longer. Default: 10.

    Returns:
        The average metric change (ablated_metric - baseline_metric) across
        all resampling iterations. Negative values indicate the component
        is important for the metric.

    Example:
        >>> def logit_diff(logits):
        ...     return logits[0, -1, correct_tok] - logits[0, -1, incorrect_tok]
        >>> effect = resample_ablation(
        ...     model, tokens, "blocks.5.mlp.hook_post", logit_diff, n_samples=20
        ... )
        >>> print(f"Resample ablation effect: {effect:.4f}")

    Reference:
        Conmy et al., "Towards Automated Circuit Discovery" (2023), Section 2.
    """
    # Step 1: Get baseline metric
    baseline_logits = model(tokens)
    baseline_metric = metric_fn(baseline_logits).item()

    batch_size = tokens.shape[0]
    total_effect = 0.0

    for _ in range(n_samples):
        # Step 2: Create resampled tokens by shuffling the batch dimension
        perm = torch.randperm(batch_size, device=tokens.device)
        resampled_tokens = tokens[perm]

        # Step 3: Cache the activation from the resampled input
        _, resample_cache = model.run_with_cache(
            resampled_tokens,
            names_filter=lambda name: name == hook_name,
        )
        resampled_activation = resample_cache[hook_name]

        # Step 4: Run original tokens with the resampled activation patched in
        def ablation_hook(
            activation: Tensor,
            hook_point: HookPoint,
            _resampled_act: Tensor = resampled_activation,
        ) -> Tensor:
            return _resampled_act

        ablated_logits = model.run_with_hooks(
            tokens,
            fwd_hooks=[(hook_name, ablation_hook)],
        )
        ablated_metric = metric_fn(ablated_logits).item()
        total_effect += ablated_metric - baseline_metric

    # Step 5: Return average effect
    return total_effect / n_samples


def mean_ablation(
    model: HookedTransformer,
    tokens: Tensor,
    hook_name: str,
    mean_activation: Tensor,
    metric_fn: MetricFn,
) -> float:
    """Replace an activation with its mean value across a dataset.

    Mean ablation tests whether a component contributes information beyond
    its average behavior. The mean activation should be precomputed over a
    representative dataset (e.g., by averaging the cached activation at
    hook_name across many inputs).

    The procedure:
        1. Run the model on tokens to get the baseline metric.
        2. Run the model on tokens with the activation at hook_name replaced
           by mean_activation.
        3. Return the metric change (ablated - baseline).

    Args:
        model: A HookedTransformer model.
        tokens: Token IDs for the input to ablate. Shape: (batch, seq_len).
        hook_name: Name of the hook point to ablate. Must match one of
            model.hook_point_names().
        mean_activation: Precomputed mean activation tensor to substitute.
            Should have the same shape as the activation at hook_name
            (or broadcastable to it). Typically computed as the average
            across many inputs.
        metric_fn: Function that takes logits of shape
            (batch, seq_len, d_vocab) and returns a scalar metric.

    Returns:
        The metric change (ablated_metric - baseline_metric). Negative values
        indicate the component is important for the metric.

    Example:
        >>> # Precompute mean activation over a dataset
        >>> all_activations = []
        >>> for batch in dataloader:
        ...     _, cache = model.run_with_cache(batch, names_filter=lambda n: n == hook_name)
        ...     all_activations.append(cache[hook_name])
        >>> mean_act = torch.stack(all_activations).mean(dim=0)
        >>> effect = mean_ablation(model, tokens, hook_name, mean_act, logit_diff)

    Reference:
        Heimersheim & Janiak, "How to use and interpret activation patching" (2023).
    """
    # Step 1: Get baseline metric
    baseline_logits = model(tokens)
    baseline_metric = metric_fn(baseline_logits).item()

    # Step 2: Run with the mean activation patched in
    def mean_hook(activation: Tensor, hook_point: HookPoint) -> Tensor:
        # Expand mean_activation to match the batch dimension if needed
        if mean_activation.dim() < activation.dim():
            return mean_activation.unsqueeze(0).expand_as(activation)
        return mean_activation.expand_as(activation)

    ablated_logits = model.run_with_hooks(
        tokens,
        fwd_hooks=[(hook_name, mean_hook)],
    )
    ablated_metric = metric_fn(ablated_logits).item()

    return ablated_metric - baseline_metric


def zero_ablation(
    model: HookedTransformer,
    tokens: Tensor,
    hook_name: str,
    metric_fn: MetricFn,
) -> float:
    """Replace an activation with zeros.

    Zero ablation is the simplest ablation method: it completely removes
    the contribution of a component by setting its output to zero. This
    tests whether the component produces any useful signal at all.

    Note: Zero ablation can be misleading for components whose mean
    activation is far from zero (e.g., residual stream positions with
    large norms). In such cases, mean ablation or resample ablation
    may provide more meaningful results.

    The procedure:
        1. Run the model on tokens to get the baseline metric.
        2. Run the model on tokens with the activation at hook_name
           replaced by a zero tensor of the same shape.
        3. Return the metric change (ablated - baseline).

    Args:
        model: A HookedTransformer model.
        tokens: Token IDs for the input to ablate. Shape: (batch, seq_len).
        hook_name: Name of the hook point to ablate. Must match one of
            model.hook_point_names().
        metric_fn: Function that takes logits of shape
            (batch, seq_len, d_vocab) and returns a scalar metric.

    Returns:
        The metric change (ablated_metric - baseline_metric). Negative values
        indicate the component is important for the metric.

    Example:
        >>> effect = zero_ablation(model, tokens, "blocks.3.mlp.hook_post", logit_diff)
        >>> print(f"Zero ablation effect: {effect:.4f}")
    """
    # Step 1: Get baseline metric
    baseline_logits = model(tokens)
    baseline_metric = metric_fn(baseline_logits).item()

    # Step 2: Run with the activation zeroed out
    def zero_hook(activation: Tensor, hook_point: HookPoint) -> Tensor:
        return torch.zeros_like(activation)

    ablated_logits = model.run_with_hooks(
        tokens,
        fwd_hooks=[(hook_name, zero_hook)],
    )
    ablated_metric = metric_fn(ablated_logits).item()

    return ablated_metric - baseline_metric
