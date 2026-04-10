"""Example 02: Activation Patching
===================================

This example demonstrates:
1. Basic activation patching (interchange intervention)
2. Scanning across hook points with get_activation_patch_results
3. Zero ablation
4. Causal tracing
5. Path patching between specific components

Uses a tiny model to illustrate the API without GPU.
"""

import torch
from mech_interp.models import TransformerConfig, HookedTransformer
from mech_interp.activation_patching import (
    activation_patch,
    get_activation_patch_results,
    zero_ablation,
    mean_ablation,
    causal_trace,
    path_patch,
)

# -------------------------------------------------------------------------
# 1. Setup: create a small model and define clean/corrupt inputs
# -------------------------------------------------------------------------
cfg = TransformerConfig(
    d_model=64, n_layers=2, n_heads=2, d_vocab=100, n_ctx=32, device="cpu"
)
model = HookedTransformer(cfg)

# Clean input: a specific sequence we want the model to process
clean_tokens = torch.randint(0, cfg.d_vocab, (1, 16))
# Corrupt input: a different sequence serving as the counterfactual baseline
corrupt_tokens = torch.randint(0, cfg.d_vocab, (1, 16))

# Define a metric function: difference in logits between two specific tokens
# at the last position (a simplified "logit difference" metric)
correct_token = 5
incorrect_token = 10


def logit_diff(logits):
    """Compute logit difference at the last sequence position."""
    return logits[0, -1, correct_token] - logits[0, -1, incorrect_token]


# Compute baseline metrics
clean_logits = model(clean_tokens)
corrupt_logits = model(corrupt_tokens)
clean_metric = logit_diff(clean_logits).item()
corrupt_metric = logit_diff(corrupt_logits).item()
print(f"Clean metric (logit diff): {clean_metric:.4f}")
print(f"Corrupt metric (logit diff): {corrupt_metric:.4f}")

# -------------------------------------------------------------------------
# 2. Basic activation patching at a single hook point
# -------------------------------------------------------------------------
# Replace the attention result at layer 0 during the corrupt run
# with the clean version, and measure the effect
patched_metric = activation_patch(
    model,
    clean_tokens=clean_tokens,
    corrupt_tokens=corrupt_tokens,
    hook_name="blocks.0.attn.hook_result",
    metric_fn=logit_diff,
)
print(f"\nPatched metric (layer 0 attn result): {patched_metric.item():.4f}")
print(f"  Recovery toward clean: {(patched_metric.item() - corrupt_metric):.4f}")

# Without a metric function, we get the raw patched logits back
patched_logits = activation_patch(
    model,
    clean_tokens=clean_tokens,
    corrupt_tokens=corrupt_tokens,
    hook_name="blocks.0.attn.hook_result",
)
print(f"Patched logits shape: {patched_logits.shape}")

# -------------------------------------------------------------------------
# 3. Scan across all residual stream hook points
# -------------------------------------------------------------------------
resid_hooks = [
    f"blocks.{layer}.hook_resid_{pos}"
    for layer in range(cfg.n_layers)
    for pos in ["pre", "mid", "post"]
]

results = get_activation_patch_results(
    model,
    clean_tokens=clean_tokens,
    corrupt_tokens=corrupt_tokens,
    hook_names=resid_hooks,
    metric_fn=logit_diff,
)

print("\nActivation patching results across residual stream positions:")
for hook_name, metric_change in sorted(results.items()):
    print(f"  {hook_name}: metric change = {metric_change:+.4f}")

# -------------------------------------------------------------------------
# 4. Zero ablation
# -------------------------------------------------------------------------
# Measure the effect of completely zeroing out a component
for layer in range(cfg.n_layers):
    for component in ["attn.hook_result", "mlp.hook_post"]:
        hook_name = f"blocks.{layer}.{component}"
        effect = zero_ablation(model, clean_tokens, hook_name, logit_diff)
        print(f"\nZero ablation at {hook_name}: effect = {effect:+.4f}")

# -------------------------------------------------------------------------
# 5. Mean ablation
# -------------------------------------------------------------------------
# First compute the mean activation over some data
mean_data = torch.randint(0, cfg.d_vocab, (10, 16))
_, mean_cache = model.run_with_cache(
    mean_data,
    names_filter=lambda n: n == "blocks.0.attn.hook_result",
)
mean_activation = mean_cache["blocks.0.attn.hook_result"].mean(dim=0)

effect = mean_ablation(
    model,
    clean_tokens,
    "blocks.0.attn.hook_result",
    mean_activation,
    logit_diff,
)
print(f"\nMean ablation at blocks.0.attn.hook_result: effect = {effect:+.4f}")

# -------------------------------------------------------------------------
# 6. Causal tracing
# -------------------------------------------------------------------------
# Define a corruption function (add random noise to token IDs)
def corrupt_fn(tokens):
    """Replace the middle tokens with random ones."""
    corrupted = tokens.clone()
    mid = tokens.shape[1] // 2
    corrupted[0, mid - 2 : mid + 2] = torch.randint(0, cfg.d_vocab, (4,))
    return corrupted


trace_results = causal_trace(
    model,
    tokens=clean_tokens,
    corrupt_fn=corrupt_fn,
    hook_names=[f"blocks.{l}.hook_resid_post" for l in range(cfg.n_layers)],
    metric_fn=logit_diff,
)

print("\nCausal tracing results (fraction of metric recovered):")
for hook_name, recovery in sorted(trace_results.items()):
    print(f"  {hook_name}: {recovery:.4f}")

# -------------------------------------------------------------------------
# 7. Path patching between specific components
# -------------------------------------------------------------------------
# Measure the effect flowing through a specific path:
# layer 0 attention result -> layer 1 attention result
path_result = path_patch(
    model,
    clean_tokens=clean_tokens,
    corrupt_tokens=corrupt_tokens,
    sender_hook="blocks.0.attn.hook_result",
    receiver_hook="blocks.1.attn.hook_result",
    metric_fn=logit_diff,
)
print(f"\nPath patch (L0 attn -> L1 attn): metric = {path_result:.4f}")

print("\nDone! All activation patching methods demonstrated.")
