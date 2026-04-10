"""Example 03: Training a Sparse Autoencoder
=============================================

This example demonstrates:
1. Collecting activations from a HookedTransformer
2. Configuring and training a StandardSAE
3. Inspecting trained features and sparsity
4. Using the FeatureAnalyzer for post-training analysis
5. Brief comparison with TopKSAE and JumpReLUSAE

Uses a tiny model and SAE for fast CPU-only training.
"""

import torch
from mech_interp.models import TransformerConfig, HookedTransformer
from mech_interp.sae import SAEConfig, StandardSAE, TopKSAE, JumpReLUSAE, SAETrainer, FeatureAnalyzer

# -------------------------------------------------------------------------
# 1. Create a small transformer and collect activations
# -------------------------------------------------------------------------
model_cfg = TransformerConfig(
    d_model=64, n_layers=2, n_heads=2, d_vocab=100, n_ctx=32, device="cpu"
)
model = HookedTransformer(model_cfg)

# Generate some random data and collect MLP activations from layer 0
n_batches = 20
batch_size = 8
seq_len = 16

all_activations = []
for _ in range(n_batches):
    tokens = torch.randint(0, model_cfg.d_vocab, (batch_size, seq_len))
    acts = SAETrainer.collect_activations(
        model, tokens, hook_name="blocks.0.mlp.hook_post"
    )
    # Flatten batch and sequence dimensions: (batch*seq, d_model) -> stacked later
    all_activations.append(acts.reshape(-1, model_cfg.d_model))

activations = torch.cat(all_activations, dim=0)
print(f"Collected {activations.shape[0]} activation vectors of dimension {activations.shape[1]}")

# -------------------------------------------------------------------------
# 2. Configure and create a StandardSAE
# -------------------------------------------------------------------------
sae_cfg = SAEConfig(
    d_model=model_cfg.d_model,   # 64
    d_sae=model_cfg.d_model * 4,  # 256 (4x expansion)
    l1_coeff=1e-3,
    lr=1e-3,
    normalize_decoder=True,
    device="cpu",
)
sae = StandardSAE(sae_cfg)
print(f"\nStandard SAE: d_model={sae_cfg.d_model}, d_sae={sae_cfg.d_sae}")
print(f"  Parameters: {sum(p.numel() for p in sae.parameters()):,}")

# -------------------------------------------------------------------------
# 3. Train the SAE using the trainer
# -------------------------------------------------------------------------
# Create an iterator that yields batches of activations
def activation_iterator(data, batch_size=64):
    """Infinite iterator over activation batches."""
    n = data.shape[0]
    while True:
        indices = torch.randint(0, n, (batch_size,))
        yield data[indices]

trainer = SAETrainer(sae, sae_cfg)

n_steps = 200
print(f"\nTraining StandardSAE for {n_steps} steps...")
metrics = trainer.train(
    activation_source=activation_iterator(activations, batch_size=64),
    n_steps=n_steps,
    log_every=50,
    verbose=True,
)

# Show final metrics
final = metrics[-1]
print(f"\nFinal training metrics:")
print(f"  Total loss: {final['total_loss']:.4f}")
print(f"  MSE loss:   {final['mse_loss']:.4f}")
print(f"  L1 loss:    {final.get('l1_loss', 0):.4f}")
print(f"  L0 (avg active features): {final['l0']:.1f}")

# -------------------------------------------------------------------------
# 4. Inspect the trained SAE
# -------------------------------------------------------------------------
sae.eval()

# Encode some activations
sample_acts = activations[:100]
features = sae.encode(sample_acts)
print(f"\nEncoded features shape: {features.shape}")
print(f"  Mean L0 (active features): {(features > 0).float().sum(dim=-1).mean():.1f}")
print(f"  Max feature activation: {features.max():.4f}")

# Reconstruct and compute reconstruction quality
x_hat = sae.decode(features)
mse = (sample_acts - x_hat).pow(2).mean().item()
print(f"  Reconstruction MSE: {mse:.6f}")

# -------------------------------------------------------------------------
# 5. Feature analysis with FeatureAnalyzer
# -------------------------------------------------------------------------
analyzer = FeatureAnalyzer(sae)

# Compute firing rates for all features
density = analyzer.compute_feature_density(activations[:500])
print(f"\nFeature density analysis:")
print(f"  Mean firing rate: {density.mean():.4f}")
print(f"  Max firing rate:  {density.max():.4f}")
print(f"  Min firing rate:  {density.min():.6f}")

# Find dead features
dead_features = analyzer.find_dead_features(activations[:500], threshold=1e-4)
print(f"  Dead features (firing rate < 1e-4): {len(dead_features)} / {sae_cfg.d_sae}")

# Get statistics for all features
stats = analyzer.compute_feature_stats(activations[:500])
print(f"  Total features analyzed: {len(stats)}")
# Show top 5 most active features
active_stats = sorted(stats, key=lambda s: s.firing_rate, reverse=True)[:5]
for s in active_stats:
    print(f"    Feature {s.feature_idx}: firing_rate={s.firing_rate:.4f}, "
          f"mean_active={s.mean_active_value:.4f}, max={s.max_activation:.4f}")

# Find max-activating examples for a specific feature
top_examples = analyzer.get_max_activating_examples(
    activations[:500], feature_idx=0, k=5
)
print(f"\nTop 5 max-activating examples for feature 0:")
for ex in top_examples:
    print(f"  activation={ex.activation_value:.4f}, batch_idx={ex.batch_idx}, pos={ex.position}")

# -------------------------------------------------------------------------
# 6. Brief TopK SAE comparison
# -------------------------------------------------------------------------
topk_cfg = SAEConfig(
    d_model=model_cfg.d_model, d_sae=model_cfg.d_model * 4,
    k=10, lr=1e-3, device="cpu",
)
topk_sae = TopKSAE(topk_cfg)

# Quick forward pass to verify
x_hat_topk, features_topk, loss_topk = topk_sae(sample_acts)
l0_topk = (features_topk > 0).float().sum(dim=-1).mean()
print(f"\nTopK SAE (k={topk_cfg.k}):")
print(f"  L0 = {l0_topk.item():.1f} (should be exactly {topk_cfg.k})")
print(f"  MSE = {loss_topk['mse_loss'].item():.4f}")

# -------------------------------------------------------------------------
# 7. Brief JumpReLU SAE comparison
# -------------------------------------------------------------------------
jr_cfg = SAEConfig(
    d_model=model_cfg.d_model, d_sae=model_cfg.d_model * 4,
    l1_coeff=1e-3, lr=1e-3, jumprelu_init_threshold=0.01, device="cpu",
)
jr_sae = JumpReLUSAE(jr_cfg)

x_hat_jr, features_jr, loss_jr = jr_sae(sample_acts)
l0_jr = (features_jr > 0).float().sum(dim=-1).mean()
print(f"\nJumpReLU SAE:")
print(f"  L0 = {l0_jr.item():.1f}")
print(f"  MSE = {loss_jr['mse_loss'].item():.4f}")
print(f"  Mean threshold: {jr_sae.threshold.mean().item():.4f}")

print("\nDone! SAE training and analysis complete.")
