"""Example 08: Toy Models of Superposition
============================================

This example demonstrates:
1. Creating and training a ToyModelSuperposition
2. Analyzing learned feature geometry
3. Measuring interference between features
4. Exploring the phase transition from dedicated to superposition

Superposition is the phenomenon where neural networks represent more features
than they have dimensions using non-orthogonal directions. This works when
features are sparse (rarely active simultaneously).

Reference: "Toy Models of Superposition" (Elhage et al., 2022)
"""

import torch
from mech_interp.superposition import (
    ToyModelSuperposition,
    FeatureGeometry,
    InterferenceMeasurer,
)
from mech_interp.utils.data import generate_synthetic_features

# -------------------------------------------------------------------------
# 1. Create and train a toy model of superposition
# -------------------------------------------------------------------------
print("=== Toy Model of Superposition ===\n")

# More features than hidden dimensions -> forces superposition
n_features = 20
d_hidden = 5
feature_probability = 0.05  # Features are sparse (5% chance of being active)

toy_model = ToyModelSuperposition(
    n_features=n_features,
    d_hidden=d_hidden,
    feature_probability=feature_probability,
)

print(f"Model: {n_features} features -> {d_hidden} hidden dims -> {n_features} features")
print(f"Feature probability: {feature_probability}")
print(f"Compression ratio: {n_features / d_hidden:.1f}x")
print(f"Importance weights (first 10): {toy_model.importance[:10].tolist()}")

# Train the model
print("\nTraining toy model...")
losses = toy_model.train_model(
    n_steps=2000,
    batch_size=256,
    lr=1e-3,
    verbose=True,
)
print(f"Final loss: {losses[-1]:.6f}")

# -------------------------------------------------------------------------
# 2. Analyze the trained model
# -------------------------------------------------------------------------
print("\n=== Superposition Analysis ===\n")

analysis = toy_model.analyze()
print(f"Features actively represented (norm > 0.1): {analysis.n_represented} / {n_features}")
print(f"Final loss: {analysis.final_loss:.6f}")

# Feature norms show which features are represented
print(f"\nFeature norms (strength of representation):")
for i in range(n_features):
    norm = analysis.feature_norms[i].item()
    importance = toy_model.importance[i].item()
    bar = "#" * int(norm * 20)
    print(f"  Feature {i:2d} (importance={importance:.3f}): norm={norm:.3f} {bar}")

# Effective dimensionality
print(f"\nEffective dimensionality per feature:")
for i in range(min(10, n_features)):
    dim = analysis.dimensionality[i].item()
    print(f"  Feature {i:2d}: dim={dim:.3f}")

# -------------------------------------------------------------------------
# 3. Feature geometry analysis
# -------------------------------------------------------------------------
print("\n=== Feature Geometry ===\n")

W = toy_model.W.data  # (d_hidden, n_features)
geometry = FeatureGeometry.analyze(
    W,
    importance=toy_model.importance,
    sparsity=feature_probability,
)

print(f"Mean interference: {geometry.mean_interference:.4f}")
print(f"Max interference:  {geometry.max_interference:.4f}")

# Show pairwise cosines between features
print(f"\nPairwise cosine similarities (top 10 most similar pairs):")
cosines = geometry.pairwise_cosines
n = cosines.size(0)
pairs = []
for i in range(n):
    for j in range(i + 1, n):
        pairs.append((i, j, cosines[i, j].abs().item()))
pairs.sort(key=lambda x: -x[2])
for i, j, cos in pairs[:10]:
    print(f"  Features {i} and {j}: |cos| = {cos:.4f}")

# Feature benefit (net value of representing each feature)
print(f"\nFeature benefit (positive = worth representing):")
for i in range(min(10, n_features)):
    benefit = geometry.feature_benefit[i].item()
    status = "represented" if benefit > 0 else "not worth it"
    print(f"  Feature {i:2d}: benefit={benefit:+.4f} ({status})")

# -------------------------------------------------------------------------
# 4. Interference measurement
# -------------------------------------------------------------------------
print("\n=== Interference Analysis ===\n")

measurer = InterferenceMeasurer()

# Pairwise interference
interference_matrix = measurer.measure_pairwise(W)
print(f"Interference matrix shape: {interference_matrix.shape}")

# Overall superposition score
superposition_score = measurer.compute_superposition_score(W)
print(f"Superposition score: {superposition_score:.4f}")
print("  (Higher = more superposition)")

# Find highly interfering feature pairs
interfering_pairs = measurer.find_interfering_pairs(W, threshold=0.05)
print(f"\nHighly interfering pairs (threshold=0.05): {len(interfering_pairs)}")
for feat_i, feat_j, val in interfering_pairs[:5]:
    print(f"  Features {feat_i} and {feat_j}: interference={val:.4f}")

# Neuron polysemanticity
polysemanticity = measurer.measure_neuron_polysemanticity(W, threshold=0.1)
print(f"\nNeuron polysemanticity (features per neuron):")
for neuron in range(d_hidden):
    n_features_per_neuron = polysemanticity[neuron].item()
    bar = "#" * int(n_features_per_neuron)
    print(f"  Neuron {neuron}: {n_features_per_neuron:.0f} features {bar}")

# -------------------------------------------------------------------------
# 5. Compare different sparsity levels
# -------------------------------------------------------------------------
print("\n=== Effect of Sparsity on Superposition ===\n")

for prob in [0.5, 0.1, 0.01]:
    model_sp = ToyModelSuperposition(
        n_features=n_features,
        d_hidden=d_hidden,
        feature_probability=prob,
    )
    losses_sp = model_sp.train_model(n_steps=1000, batch_size=256, lr=1e-3, verbose=False)
    analysis_sp = model_sp.analyze()
    sp_score = InterferenceMeasurer.compute_superposition_score(model_sp.W.data)

    print(f"  Sparsity p={prob:.2f}: "
          f"represented={analysis_sp.n_represented}/{n_features}, "
          f"superposition_score={sp_score:.4f}, "
          f"loss={losses_sp[-1]:.6f}")

# -------------------------------------------------------------------------
# 6. Visualize the weight matrix structure
# -------------------------------------------------------------------------
print("\n=== Weight Matrix Structure ===\n")

# The W matrix shows how features are encoded in hidden space
W_np = W.detach().numpy()
print(f"Weight matrix W shape: {W.shape} (d_hidden x n_features)")
print(f"  Column norms (first 10): {[f'{W[:, i].norm().item():.3f}' for i in range(10)]}")

# Gram matrix W^T W shows feature overlap
gram = (W.T @ W).detach()
print(f"\nGram matrix W^T W diagonal (feature norms squared, first 10):")
print(f"  {[f'{gram[i, i].item():.3f}' for i in range(10)]}")

print("\nDone! Superposition analysis complete.")
