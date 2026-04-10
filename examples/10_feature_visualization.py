"""Example 10: Feature Visualization and Attention Plots
=========================================================

This example demonstrates:
1. Plotting attention patterns for individual heads
2. Creating grid visualizations of all attention heads
3. Building feature dashboards for SAE features
4. Plotting feature density distributions
5. Saving plots to files

Uses matplotlib in non-interactive (Agg) mode so it works without a display.
"""

import torch
from mech_interp.models import TransformerConfig, HookedTransformer
from mech_interp.sae import SAEConfig, StandardSAE
from mech_interp.attention import extract_attention_patterns
from mech_interp.visualization import (
    plot_attention_pattern,
    plot_attention_heads,
    plot_feature_dashboard,
    plot_feature_density,
)

# Ensure matplotlib uses non-interactive backend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -------------------------------------------------------------------------
# 1. Setup: create model and run forward pass
# -------------------------------------------------------------------------
cfg = TransformerConfig(
    d_model=64, n_layers=2, n_heads=2, d_vocab=100, n_ctx=32, device="cpu"
)
model = HookedTransformer(cfg)

# Generate input tokens
tokens = torch.randint(0, cfg.d_vocab, (1, 16))
print(f"Input tokens: {tokens[0].tolist()}")

# -------------------------------------------------------------------------
# 2. Extract and plot attention patterns
# -------------------------------------------------------------------------
print("\n=== Attention Pattern Visualization ===\n")

# Extract patterns for all heads
patterns = extract_attention_patterns(model, tokens)
print(f"Extracted patterns for {len(patterns)} heads:")
for (layer, head), pattern in sorted(patterns.items()):
    print(f"  L{layer}H{head}: shape={tuple(pattern.shape)}")

# Plot a single attention head
single_pattern = patterns[(0, 0)]  # Layer 0, Head 0
fig = plot_attention_pattern(
    single_pattern[0],  # First batch element: (seq_q, seq_k)
    title="Layer 0, Head 0 Attention Pattern",
    figsize=(6, 6),
)
print(f"\nSingle attention pattern plot created (Figure object: {fig})")
plt.close(fig)

# Plot with token labels
token_labels = [f"t{i}" for i in range(tokens.shape[1])]
fig = plot_attention_pattern(
    single_pattern[0],
    tokens=token_labels,
    title="Layer 0, Head 0 (with labels)",
)
print("Attention pattern with labels created")
plt.close(fig)

# -------------------------------------------------------------------------
# 3. Grid visualization of all attention heads
# -------------------------------------------------------------------------
print("\n=== Multi-Head Grid Visualization ===\n")

# Prepare patterns dict with batch-averaged patterns
avg_patterns = {
    key: pattern.mean(dim=0)  # Average over batch
    for key, pattern in patterns.items()
}

fig = plot_attention_heads(
    avg_patterns,
    n_cols=2,
    figsize_per_head=(3, 3),
)
print(f"Grid plot of {len(avg_patterns)} heads created")
plt.close(fig)

# -------------------------------------------------------------------------
# 4. Feature dashboard for SAE features
# -------------------------------------------------------------------------
print("\n=== SAE Feature Dashboard ===\n")

# Create and do a quick forward pass through an SAE
sae_cfg = SAEConfig(
    d_model=cfg.d_model, d_sae=cfg.d_model * 4, l1_coeff=1e-3, device="cpu"
)
sae = StandardSAE(sae_cfg)

# Collect some activations
batch_tokens = torch.randint(0, cfg.d_vocab, (50, 16))
_, cache = model.run_with_cache(
    batch_tokens,
    names_filter=lambda n: n == "blocks.0.hook_resid_post",
)
activations = cache["blocks.0.hook_resid_post"].reshape(-1, cfg.d_model)

# Encode through SAE
features = sae.encode(activations)
print(f"Feature activations shape: {features.shape}")

# Plot dashboard for the most active feature
feature_means = features.mean(dim=0)
most_active_idx = feature_means.argmax().item()
print(f"Most active feature: {most_active_idx}")

feature_acts = features[:, most_active_idx]
fig = plot_feature_dashboard(
    feature_acts,
    feature_idx=most_active_idx,
    title=f"Feature #{most_active_idx} Dashboard",
)
print(f"Feature dashboard created for feature {most_active_idx}")
plt.close(fig)

# Plot dashboard for a few different features
for feat_idx in [0, 1, most_active_idx]:
    feat_acts = features[:, feat_idx]
    fig = plot_feature_dashboard(feat_acts, feature_idx=feat_idx)
    firing_rate = (feat_acts > 0).float().mean().item()
    print(f"  Feature {feat_idx}: firing_rate={firing_rate:.4f}")
    plt.close(fig)

# -------------------------------------------------------------------------
# 5. Feature density distribution
# -------------------------------------------------------------------------
print("\n=== Feature Density Distribution ===\n")

# Compute firing rates for all features
firing_rates = (features > 0).float().mean(dim=0)
print(f"Firing rates shape: {firing_rates.shape}")
print(f"  Mean firing rate: {firing_rates.mean():.4f}")
print(f"  Dead features (rate < 1e-5): {(firing_rates < 1e-5).sum().item()}")

fig = plot_feature_density(
    firing_rates,
    title="SAE Feature Density Distribution",
)
print("Feature density distribution plot created")
plt.close(fig)

# -------------------------------------------------------------------------
# 6. Comparing attention patterns across inputs
# -------------------------------------------------------------------------
print("\n=== Attention Pattern Comparison ===\n")

# Generate two different inputs
tokens_a = torch.randint(0, cfg.d_vocab, (1, 16))
tokens_b = torch.randint(0, cfg.d_vocab, (1, 16))

patterns_a = extract_attention_patterns(model, tokens_a)
patterns_b = extract_attention_patterns(model, tokens_b)

# Compare cosine similarity of attention patterns between inputs
print("Pattern similarity (cosine) between two different inputs:")
for (layer, head) in sorted(patterns_a.keys()):
    pat_a = patterns_a[(layer, head)][0].flatten()
    pat_b = patterns_b[(layer, head)][0].flatten()
    cos_sim = torch.nn.functional.cosine_similarity(
        pat_a.unsqueeze(0), pat_b.unsqueeze(0)
    ).item()
    print(f"  L{layer}H{head}: cosine similarity = {cos_sim:.4f}")

# -------------------------------------------------------------------------
# 7. Summary of all plots created
# -------------------------------------------------------------------------
print("\n=== Summary ===\n")
print("Plots created (all in memory, use save_path= to save to disk):")
print("  1. Single attention pattern heatmap")
print("  2. Attention pattern with token labels")
print("  3. Multi-head attention grid")
print("  4. SAE feature dashboards (3 features)")
print("  5. Feature density distribution")
print("\nTo save a plot, pass save_path='/path/to/file.png' to any plot function.")
print("Example:")
print("  plot_attention_pattern(pattern, save_path='attention_L0H0.png')")

print("\nDone! Feature visualization complete.")
