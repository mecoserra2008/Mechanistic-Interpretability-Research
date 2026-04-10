"""Example 09: Transcoders
===========================

This example demonstrates:
1. Collecting paired MLP input/output activations
2. Training a standard Transcoder on MLP activations
3. Training a SkipTranscoder with an affine bypass
4. Using a CrossLayerTranscoder for multi-layer features
5. Comparing transcoder reconstruction quality

Transcoders map the input of an MLP layer to its output through a sparse
bottleneck, learning a dictionary of features that explains the MLP's computation.

Reference: "Transcoders Beat Sparse Autoencoders for Interpretability" (ICLR 2025)
"""

import torch
from mech_interp.models import TransformerConfig, HookedTransformer
from mech_interp.transcoders import (
    TranscoderConfig,
    Transcoder,
    SkipTranscoder,
    CrossLayerTranscoder,
    TranscoderTrainer,
)

# -------------------------------------------------------------------------
# 1. Create a model and collect MLP input/output pairs
# -------------------------------------------------------------------------
model_cfg = TransformerConfig(
    d_model=64, n_layers=2, n_heads=2, d_vocab=100, n_ctx=32, device="cpu"
)
model = HookedTransformer(model_cfg)

# Collect paired activations from layer 0's MLP
print("=== Collecting MLP Activation Pairs ===\n")

all_inputs = []
all_outputs = []
for _ in range(20):
    tokens = torch.randint(0, model_cfg.d_vocab, (8, 16))
    mlp_input, mlp_output = TranscoderTrainer.collect_mlp_pairs(model, tokens, layer=0)
    # Flatten batch and sequence dimensions
    all_inputs.append(mlp_input.reshape(-1, mlp_input.size(-1)))
    all_outputs.append(mlp_output.reshape(-1, mlp_output.size(-1)))

mlp_inputs = torch.cat(all_inputs, dim=0)
mlp_outputs = torch.cat(all_outputs, dim=0)
print(f"Collected {mlp_inputs.shape[0]} paired activation vectors")
print(f"  MLP input dimension (d_mlp): {mlp_inputs.shape[1]}")
print(f"  MLP output dimension (d_mlp): {mlp_outputs.shape[1]}")

# Note: hook_pre gives pre-activation (d_mlp), hook_post gives post-activation (d_mlp)
# The transcoder maps d_model -> d_model, but these are d_mlp activations.
# For a proper transcoder we need residual-stream-level pairs.
# Let us collect those instead.
all_resid_inputs = []
all_resid_outputs = []
for _ in range(20):
    tokens = torch.randint(0, model_cfg.d_vocab, (8, 16))
    _, cache = model.run_with_cache(
        tokens,
        names_filter=lambda n: n in (
            "blocks.0.hook_resid_mid",
            "blocks.0.hook_resid_post",
        ),
    )
    resid_in = cache["blocks.0.hook_resid_mid"]
    resid_out = cache["blocks.0.hook_resid_post"]
    # The MLP contribution is resid_post - resid_mid
    mlp_contribution = resid_out - resid_in
    all_resid_inputs.append(resid_in.reshape(-1, model_cfg.d_model))
    all_resid_outputs.append(mlp_contribution.reshape(-1, model_cfg.d_model))

resid_inputs = torch.cat(all_resid_inputs, dim=0)
mlp_contributions = torch.cat(all_resid_outputs, dim=0)
print(f"\nResidual stream pairs: {resid_inputs.shape[0]} vectors, d_model={model_cfg.d_model}")

# -------------------------------------------------------------------------
# 2. Train a standard Transcoder
# -------------------------------------------------------------------------
print("\n=== Standard Transcoder ===\n")

tc_cfg = TranscoderConfig(
    d_model=model_cfg.d_model,
    d_hidden=model_cfg.d_model * 4,  # 256 hidden features
    l1_coeff=1e-3,
    lr=1e-3,
    device="cpu",
)
transcoder = Transcoder(tc_cfg)
print(f"Transcoder: d_model={tc_cfg.d_model}, d_hidden={tc_cfg.d_hidden}")

# Create paired data iterator
def paired_iterator(inputs, outputs, batch_size=64):
    n = inputs.shape[0]
    while True:
        idx = torch.randint(0, n, (batch_size,))
        yield inputs[idx], outputs[idx]

trainer = TranscoderTrainer(transcoder, tc_cfg)
print(f"Training for 200 steps...")
metrics = trainer.train(
    data_source=paired_iterator(resid_inputs, mlp_contributions),
    n_steps=200,
    log_every=50,
    verbose=True,
)

final = metrics[-1]
print(f"\nFinal metrics:")
print(f"  Total loss: {final['total_loss']:.4f}")
print(f"  MSE loss:   {final['mse_loss']:.4f}")
print(f"  L1 loss:    {final['l1_loss']:.4f}")
print(f"  L0: {final['l0']:.1f}")

# Test reconstruction quality
transcoder.eval()
sample_in = resid_inputs[:100]
sample_out = mlp_contributions[:100]
predicted, features, _ = transcoder(sample_in)
recon_mse = (sample_out - predicted).pow(2).mean().item()
print(f"\nReconstruction MSE on test set: {recon_mse:.6f}")
print(f"Active features (L0): {(features > 0).float().sum(dim=-1).mean():.1f}")

# -------------------------------------------------------------------------
# 3. Train a SkipTranscoder
# -------------------------------------------------------------------------
print("\n=== Skip Transcoder ===\n")

skip_cfg = TranscoderConfig(
    d_model=model_cfg.d_model,
    d_hidden=model_cfg.d_model * 4,
    l1_coeff=1e-3,
    lr=1e-3,
    skip_connection=True,
    device="cpu",
)
skip_tc = SkipTranscoder(skip_cfg)
print("SkipTranscoder has an affine skip connection for the linear part")

skip_trainer = TranscoderTrainer(skip_tc, skip_cfg)
print("Training for 200 steps...")
skip_metrics = skip_trainer.train(
    data_source=paired_iterator(resid_inputs, mlp_contributions),
    n_steps=200,
    log_every=50,
    verbose=True,
)

skip_final = skip_metrics[-1]
print(f"\nFinal metrics:")
print(f"  Total loss: {skip_final['total_loss']:.4f}")
print(f"  MSE loss:   {skip_final['mse_loss']:.4f}")
print(f"  L0: {skip_final['l0']:.1f}")

# Compare skip vs standard
skip_tc.eval()
skip_pred, skip_feats, _ = skip_tc(sample_in)
skip_recon_mse = (sample_out - skip_pred).pow(2).mean().item()
print(f"\nSkip transcoder MSE: {skip_recon_mse:.6f}")
print(f"Standard transcoder MSE: {recon_mse:.6f}")
print(f"Skip improvement: {(recon_mse - skip_recon_mse) / recon_mse * 100:.1f}%")

# -------------------------------------------------------------------------
# 4. CrossLayerTranscoder
# -------------------------------------------------------------------------
print("\n=== Cross-Layer Transcoder ===\n")

clt_cfg = TranscoderConfig(
    d_model=model_cfg.d_model,
    d_hidden=model_cfg.d_model * 4,
    l1_coeff=1e-3,
    n_layers=2,  # Features can contribute to 2 layers
    device="cpu",
)
clt = CrossLayerTranscoder(clt_cfg)
print(f"CrossLayerTranscoder: spans {clt_cfg.n_layers} layers")

# Collect multi-layer MLP outputs
_, cache = model.run_with_cache(
    torch.randint(0, model_cfg.d_vocab, (8, 16)),
    names_filter=lambda n: n in (
        "blocks.0.hook_resid_mid",
        "blocks.0.hook_resid_post",
        "blocks.1.hook_resid_mid",
        "blocks.1.hook_resid_post",
    ),
)

# Encode from layer 0 residual stream
residual_input = cache["blocks.0.hook_resid_mid"].reshape(-1, model_cfg.d_model)
mlp_out_0 = (cache["blocks.0.hook_resid_post"] - cache["blocks.0.hook_resid_mid"]).reshape(-1, model_cfg.d_model)
mlp_out_1 = (cache["blocks.1.hook_resid_post"] - cache["blocks.1.hook_resid_mid"]).reshape(-1, model_cfg.d_model)

# Forward pass
predictions, features, loss_dict = clt(
    residual_input,
    mlp_outputs={0: mlp_out_0, 1: mlp_out_1},
)

print(f"CLT predictions for {len(predictions)} layers:")
for layer_idx, pred in predictions.items():
    print(f"  Layer {layer_idx}: prediction shape = {pred.shape}")

if loss_dict:
    print(f"\nCLT loss: {loss_dict['total_loss'].item():.4f}")
    print(f"  MSE: {loss_dict['mse_loss'].item():.4f}")
    print(f"  L0: {loss_dict['l0'].item():.1f}")

# -------------------------------------------------------------------------
# 5. Inspect transcoder features
# -------------------------------------------------------------------------
print("\n=== Feature Inspection ===\n")

transcoder.eval()
all_features = transcoder.encode(resid_inputs[:500])
print(f"Feature activations shape: {all_features.shape}")

# Feature usage statistics
feature_firing = (all_features > 0).float().mean(dim=0)
n_active = (feature_firing > 0.01).sum().item()
n_dead = (feature_firing < 1e-5).sum().item()
print(f"Features with >1% firing rate: {n_active} / {tc_cfg.d_hidden}")
print(f"Dead features (<0.001% firing rate): {n_dead} / {tc_cfg.d_hidden}")

# Top 5 most active features
top_features = feature_firing.topk(5)
print(f"\nTop 5 most active features:")
for idx, rate in zip(top_features.indices.tolist(), top_features.values.tolist()):
    # Show what this feature's decoder direction looks like
    decoder_dir = transcoder.W_dec[idx]
    print(f"  Feature {idx}: firing_rate={rate:.4f}, "
          f"decoder_norm={decoder_dir.norm().item():.4f}")

print("\nDone! Transcoder training and analysis complete.")
