"""Example 04: Logit Lens
=========================

This example demonstrates:
1. Running the Logit Lens on a small model
2. Observing how next-token predictions evolve across layers
3. Tracking a specific token's probability across layers
4. Comparing LogitLens with TunedLens (identity-initialized)

The logit lens projects each layer's residual stream through the final
LayerNorm and Unembed to see what the model "believes" at each layer.

Reference: "Interpreting GPT: The Logit Lens" (nostalgebraist, 2020)
"""

import torch
import torch.nn.functional as F
from mech_interp.models import TransformerConfig, HookedTransformer
from mech_interp.lens import LogitLens, TunedLens

# -------------------------------------------------------------------------
# 1. Create a small model
# -------------------------------------------------------------------------
cfg = TransformerConfig(
    d_model=64, n_layers=2, n_heads=2, d_vocab=100, n_ctx=32, device="cpu"
)
model = HookedTransformer(cfg)

# Create a simple input sequence
tokens = torch.randint(0, cfg.d_vocab, (1, 16))
print(f"Input tokens: {tokens[0].tolist()}")

# -------------------------------------------------------------------------
# 2. Run the Logit Lens
# -------------------------------------------------------------------------
lens = LogitLens(model)
logits_by_layer = lens.run(model, tokens)

print(f"\nLogit Lens results for {len(logits_by_layer)} layers:")
for layer_idx, layer_logits in sorted(logits_by_layer.items()):
    print(f"  Layer {layer_idx}: logits shape = {tuple(layer_logits.shape)}")
    # Should be (batch=1, seq_len=16, d_vocab=100)

    # Get the top prediction at the last position
    last_pos_probs = F.softmax(layer_logits[0, -1], dim=-1)
    top_token = last_pos_probs.argmax().item()
    top_prob = last_pos_probs.max().item()
    print(f"    Last position: top token = {top_token}, probability = {top_prob:.4f}")

# Also get the final model output for comparison
final_logits = model(tokens)
final_probs = F.softmax(final_logits[0, -1], dim=-1)
final_top_token = final_probs.argmax().item()
print(f"\n  Final output: top token = {final_top_token}, "
      f"probability = {final_probs.max().item():.4f}")

# -------------------------------------------------------------------------
# 3. Track a specific token's probability across layers
# -------------------------------------------------------------------------
# Pick an interesting target token
target_token = tokens[0, -1].item()  # Track the actual last input token
target_pos = -1  # Look at the last sequence position

trajectory = lens.get_prediction_trajectory(
    model, tokens, target_pos=tokens.shape[1] - 1, target_token=target_token
)
print(f"\nProbability of token {target_token} across layers (at last position):")
for layer_idx in range(len(trajectory)):
    bar = "#" * int(trajectory[layer_idx].item() * 50)
    print(f"  Layer {layer_idx}: {trajectory[layer_idx].item():.4f}  {bar}")

# -------------------------------------------------------------------------
# 4. Compare predictions across all positions at each layer
# -------------------------------------------------------------------------
print("\nTop predictions at each position (layer 0 vs final):")
layer0_logits = logits_by_layer[0]  # (1, seq_len, d_vocab)
layer0_top = layer0_logits[0].argmax(dim=-1)  # (seq_len,)
final_top = final_logits[0].argmax(dim=-1)  # (seq_len,)

for pos in range(min(8, tokens.shape[1])):  # Show first 8 positions
    print(f"  Position {pos:2d}: Layer 0 predicts token {layer0_top[pos].item():3d}, "
          f"Final predicts token {final_top[pos].item():3d}")

# Count how many positions agree between layers
agreement = (layer0_top == final_top).float().mean().item()
print(f"\n  Agreement between Layer 0 and Final: {agreement*100:.1f}%")

# -------------------------------------------------------------------------
# 5. Use TunedLens (identity-initialized, so initially same as LogitLens)
# -------------------------------------------------------------------------
tuned_lens = TunedLens(model)
print("\nTuned Lens (before training -- identity-initialized):")

tuned_logits = tuned_lens.run(model, tokens)
for layer_idx, layer_logits in sorted(tuned_logits.items()):
    last_pos_probs = F.softmax(layer_logits[0, -1], dim=-1)
    top_token = last_pos_probs.argmax().item()
    top_prob = last_pos_probs.max().item()
    print(f"  Layer {layer_idx}: top token = {top_token}, prob = {top_prob:.4f}")

# Train the TunedLens briefly on some data
print("\nTraining Tuned Lens for 3 epochs...")
train_tokens = torch.randint(0, cfg.d_vocab, (32, 16))
train_result = tuned_lens.train_lens(model, train_tokens, epochs=3, lr=1e-3)
print(f"  Loss history: {[f'{l:.4f}' for l in train_result['loss_history']]}")

# Run again after training
print("\nTuned Lens (after training):")
tuned_logits_trained = tuned_lens.run(model, tokens)
for layer_idx, layer_logits in sorted(tuned_logits_trained.items()):
    last_pos_probs = F.softmax(layer_logits[0, -1], dim=-1)
    top_token = last_pos_probs.argmax().item()
    top_prob = last_pos_probs.max().item()
    print(f"  Layer {layer_idx}: top token = {top_token}, prob = {top_prob:.4f}")

# -------------------------------------------------------------------------
# 6. Entropy of predictions across layers
# -------------------------------------------------------------------------
print("\nPrediction entropy across layers (lower = more confident):")
for layer_idx in range(cfg.n_layers):
    probs = F.softmax(logits_by_layer[layer_idx][0], dim=-1)  # (seq_len, d_vocab)
    entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1).mean().item()
    print(f"  Layer {layer_idx}: entropy = {entropy:.4f}")

final_probs_all = F.softmax(final_logits[0], dim=-1)
final_entropy = -(final_probs_all * torch.log(final_probs_all + 1e-10)).sum(dim=-1).mean().item()
print(f"  Final:   entropy = {final_entropy:.4f}")

print("\nDone! Logit lens analysis complete.")
