"""Example 01: Hooked Transformer Basics
========================================

This example demonstrates:
1. Creating a small HookedTransformer from a TransformerConfig
2. Running a forward pass to get logits
3. Caching activations with run_with_cache
4. Inspecting all hook point names
5. Running with custom hooks via run_with_hooks

Uses a tiny model (d_model=64, n_layers=2, n_heads=2) that runs on CPU.
"""

import torch
from mech_interp.models import TransformerConfig, HookedTransformer, HookPoint

# -------------------------------------------------------------------------
# 1. Create a small transformer model
# -------------------------------------------------------------------------
cfg = TransformerConfig(
    d_model=64,
    n_layers=2,
    n_heads=2,
    d_vocab=100,
    n_ctx=32,
    device="cpu",
)
model = HookedTransformer(cfg)
print("Model created successfully!")
print(f"  d_model={cfg.d_model}, n_layers={cfg.n_layers}, n_heads={cfg.n_heads}")
print(f"  d_head={cfg.d_head}, d_mlp={cfg.d_mlp}")
print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")

# -------------------------------------------------------------------------
# 2. Run a forward pass
# -------------------------------------------------------------------------
# Create a batch of random token IDs
batch_size, seq_len = 2, 16
tokens = torch.randint(0, cfg.d_vocab, (batch_size, seq_len))
print(f"\nInput tokens shape: {tokens.shape}")

# Forward pass returns logits
logits = model(tokens)
print(f"Output logits shape: {logits.shape}")
# Expected: (batch_size, seq_len, d_vocab)
assert logits.shape == (batch_size, seq_len, cfg.d_vocab)

# -------------------------------------------------------------------------
# 3. Inspect hook points
# -------------------------------------------------------------------------
hook_names = model.hook_point_names()
print(f"\nModel has {len(hook_names)} hook points:")
for name in hook_names:
    print(f"  {name}")

# We can also get HookPoint objects directly
hook_points = model.all_hook_points()
print(f"\nTotal HookPoint modules: {len(hook_points)}")

# -------------------------------------------------------------------------
# 4. Cache activations with run_with_cache
# -------------------------------------------------------------------------
logits, cache = model.run_with_cache(tokens)
print(f"\nCached {len(cache)} activations:")
for name in sorted(cache.keys()):
    tensor = cache[name]
    print(f"  {name}: shape={tuple(tensor.shape)}")

# Access specific activations
attn_pattern_L0 = cache["blocks.0.attn.hook_pattern"]
print(f"\nLayer 0 attention pattern shape: {attn_pattern_L0.shape}")
# Expected: (batch, n_heads, seq_len, seq_len)
assert attn_pattern_L0.shape == (batch_size, cfg.n_heads, seq_len, seq_len)

# Attention patterns should sum to 1 along the key dimension
attn_sums = attn_pattern_L0.sum(dim=-1)
print(f"Attention pattern row sums (should be ~1.0): {attn_sums[0, 0, 0].item():.6f}")

# Residual stream activations
resid_post_L0 = cache["blocks.0.hook_resid_post"]
print(f"Layer 0 residual stream shape: {resid_post_L0.shape}")
# Expected: (batch, seq_len, d_model)
assert resid_post_L0.shape == (batch_size, seq_len, cfg.d_model)

# -------------------------------------------------------------------------
# 5. Cache with a filter (only attention patterns)
# -------------------------------------------------------------------------
logits, filtered_cache = model.run_with_cache(
    tokens,
    names_filter=lambda name: "hook_pattern" in name,
)
print(f"\nFiltered cache has {len(filtered_cache)} entries (attention patterns only):")
for name in sorted(filtered_cache.keys()):
    print(f"  {name}")

# -------------------------------------------------------------------------
# 6. Run with custom hooks
# -------------------------------------------------------------------------
# Example: Zero out all attention patterns in layer 0
def zero_attention_hook(tensor, hook_point):
    """Replace all attention weights with uniform attention."""
    seq_len = tensor.shape[-1]
    uniform = torch.ones_like(tensor) / seq_len
    return uniform

logits_modified = model.run_with_hooks(
    tokens,
    fwd_hooks=[("blocks.0.attn.hook_pattern", zero_attention_hook)],
)
print(f"\nModified logits shape: {logits_modified.shape}")
print(f"Original vs modified logits differ: {not torch.allclose(logits, logits_modified)}")

# Example: Double the residual stream at layer 1
def double_residual_hook(tensor, hook_point):
    """Double the residual stream magnitude."""
    return tensor * 2.0

logits_doubled = model.run_with_hooks(
    tokens,
    fwd_hooks=[("blocks.1.hook_resid_pre", double_residual_hook)],
)
print(f"Doubled residual logits differ: {not torch.allclose(logits, logits_doubled)}")

# -------------------------------------------------------------------------
# 7. Get residual stream at a specific layer
# -------------------------------------------------------------------------
resid = model.get_residual_stream(tokens, layer=0, include_mlp=True)
print(f"\nResidual stream at layer 0 (after MLP): {resid.shape}")
assert resid.shape == (batch_size, seq_len, cfg.d_model)

resid_mid = model.get_residual_stream(tokens, layer=1, include_mlp=False)
print(f"Residual stream at layer 1 (after attn only): {resid_mid.shape}")

print("\nDone! All hook point operations work correctly.")
