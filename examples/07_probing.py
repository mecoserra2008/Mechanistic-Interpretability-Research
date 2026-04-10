"""Example 07: Probing Model Representations
=============================================

This example demonstrates:
1. Training a LinearProbe on model activations
2. Comparing linear vs nonlinear probes
3. Using ConceptProbe to test across layers
4. Extracting the learned probe direction

Probing tests whether specific information (e.g., part of speech, token parity)
is linearly decodable from model representations.

Reference: "Designing and Interpreting Probes with Control Tasks" (Hewitt & Liang, 2019)
"""

import torch
from mech_interp.models import TransformerConfig, HookedTransformer
from mech_interp.probing import LinearProbe, NonlinearProbe, ConceptProbe

# -------------------------------------------------------------------------
# 1. Setup: create model and synthetic probing data
# -------------------------------------------------------------------------
cfg = TransformerConfig(
    d_model=64, n_layers=2, n_heads=2, d_vocab=100, n_ctx=32, device="cpu"
)
model = HookedTransformer(cfg)

# Generate data: we will probe whether the model can represent a simple
# concept -- whether the token ID at a given position is even or odd.
n_samples = 200
seq_len = 16
tokens = torch.randint(0, cfg.d_vocab, (n_samples, seq_len))

# Labels: 1 if the token at position 0 is even, 0 otherwise
# This is a simple binary classification task
probe_position = 0
labels = (tokens[:, probe_position] % 2).long()
print(f"Dataset: {n_samples} samples, probing position {probe_position}")
print(f"  Class distribution: {(labels == 0).sum().item()} odd, {(labels == 1).sum().item()} even")

# -------------------------------------------------------------------------
# 2. Collect activations at each layer
# -------------------------------------------------------------------------
print("\nCollecting activations...")
activations_by_layer = {}
_, cache = model.run_with_cache(tokens)

for layer in range(cfg.n_layers):
    hook_name = f"blocks.{layer}.hook_resid_post"
    # Extract activations at the probe position
    acts = cache[hook_name][:, probe_position, :]  # (n_samples, d_model)
    activations_by_layer[layer] = acts
    print(f"  Layer {layer}: activations shape = {acts.shape}")

# -------------------------------------------------------------------------
# 3. Train a LinearProbe at each layer
# -------------------------------------------------------------------------
print("\n=== Linear Probing ===\n")

for layer in range(cfg.n_layers):
    acts = activations_by_layer[layer]
    probe = LinearProbe(d_model=cfg.d_model, n_classes=2)

    metrics = probe.train_probe(
        activations=acts,
        labels=labels,
        epochs=100,
        lr=1e-2,
        val_split=0.2,
    )

    print(f"Layer {layer}:")
    print(f"  Train accuracy: {metrics['train_accuracy']:.4f}")
    print(f"  Val accuracy:   {metrics['val_accuracy']:.4f}")

    # Evaluate on full dataset
    eval_metrics = probe.evaluate(acts, labels)
    print(f"  Full eval accuracy: {eval_metrics['accuracy']:.4f}")
    print(f"  Macro F1: {eval_metrics['f1_macro']:.4f}")

    # Get the probe direction (the linear direction encoding even/odd)
    direction = probe.get_probe_direction(class_idx=1)
    print(f"  Probe direction norm: {direction.norm():.4f} (should be ~1.0)")

# -------------------------------------------------------------------------
# 4. Train a NonlinearProbe for comparison
# -------------------------------------------------------------------------
print("\n=== Nonlinear Probing ===\n")

for layer in range(cfg.n_layers):
    acts = activations_by_layer[layer]
    nl_probe = NonlinearProbe(
        d_model=cfg.d_model,
        hidden_dim=32,
        n_classes=2,
    )

    nl_metrics = nl_probe.train_probe(
        activations=acts,
        labels=labels,
        epochs=100,
        lr=1e-2,
        val_split=0.2,
    )

    print(f"Layer {layer}:")
    print(f"  Train accuracy: {nl_metrics['train_accuracy']:.4f}")
    print(f"  Val accuracy:   {nl_metrics['val_accuracy']:.4f}")

# -------------------------------------------------------------------------
# 5. Use ConceptProbe to probe across all layers automatically
# -------------------------------------------------------------------------
print("\n=== Concept Probing ===\n")

# Define a concept function that returns labels
def is_even_token(token_ids, positions):
    """Returns 1 if the token at each probed position is even, 0 otherwise."""
    batch_labels = []
    for pos in positions:
        batch_labels.append((token_ids[:, pos] % 2).long())
    return torch.cat(batch_labels, dim=0)

concept_probe = ConceptProbe(
    model=model,
    concept_fn=is_even_token,
    concept_name="even_token",
    n_classes=2,
)

# Probe at each layer
print("Probing 'even token' concept at each layer:")
for layer in range(cfg.n_layers):
    result = concept_probe.probe_layer(
        tokens=tokens[:50],  # Use smaller subset for speed
        positions=[probe_position],
        layer=layer,
        epochs=50,
        use_nonlinear=True,
    )

    print(f"\n  Layer {layer}:")
    print(f"    Linear val accuracy:    {result.linear_val_accuracy:.4f}")
    print(f"    Nonlinear val accuracy: {result.nonlinear_val_accuracy:.4f}")
    print(f"    Is linearly represented (>0.7): {result.is_linearly_represented}")

# -------------------------------------------------------------------------
# 6. Multi-class probing example
# -------------------------------------------------------------------------
print("\n=== Multi-class Probing ===\n")

# Probe for token ID modulo 5 (5 classes)
n_classes = 5
multi_labels = (tokens[:, probe_position] % n_classes).long()
print(f"Multi-class task: token mod {n_classes}")
for c in range(n_classes):
    print(f"  Class {c}: {(multi_labels == c).sum().item()} samples")

acts = activations_by_layer[cfg.n_layers - 1]  # Use last layer
multi_probe = LinearProbe(d_model=cfg.d_model, n_classes=n_classes)
metrics = multi_probe.train_probe(
    activations=acts,
    labels=multi_labels,
    epochs=100,
    lr=1e-2,
    val_split=0.2,
)
print(f"\nLast layer, {n_classes}-class probe:")
print(f"  Train accuracy: {metrics['train_accuracy']:.4f}")
print(f"  Val accuracy:   {metrics['val_accuracy']:.4f}")
print(f"  Chance level:   {1.0/n_classes:.4f}")

print("\nDone! Probing experiments complete.")
