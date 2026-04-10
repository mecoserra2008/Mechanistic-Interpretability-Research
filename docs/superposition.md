# Superposition & Polysemanticity

Superposition is the phenomenon where neural networks represent **more features than they have dimensions** by encoding them as non-orthogonal directions in activation space. This document covers the superposition hypothesis, toy models, feature geometry analysis, and implications for interpretability.

---

## Table of Contents

1. [The Superposition Hypothesis](#the-superposition-hypothesis)
2. [Why Superposition Arises](#why-superposition-arises)
3. [Toy Models of Superposition](#toy-models-of-superposition)
4. [Feature Geometry](#feature-geometry)
5. [Phase Transitions](#phase-transitions)
6. [Implications for Interpretability](#implications-for-interpretability)
7. [API Reference](#api-reference)
8. [References](#references)

---

## The Superposition Hypothesis

The **superposition hypothesis** states that neural networks represent more features than they have neurons (or dimensions) by assigning features to non-orthogonal directions in the activation space.

In an idealized "monosemantic" network, each neuron would correspond to exactly one interpretable feature. However, real neural networks are **polysemantic**: individual neurons respond to multiple, seemingly unrelated inputs. Superposition provides a mechanistic explanation for polysemanticity.

### Key Concepts

- **Feature**: A property of the input that the network has learned to represent (e.g., "this text is about sports," "this word is a proper noun," "the sentiment is positive").
- **Monosemantic neuron**: A neuron that responds to exactly one feature.
- **Polysemantic neuron**: A neuron that responds to multiple unrelated features.
- **Superposition**: The strategy of encoding $n$ features in $d < n$ dimensions using non-orthogonal directions.

### The Trade-off

Superposition involves a fundamental trade-off:

- **Benefit**: More features can be represented in the available dimensions.
- **Cost**: Non-orthogonal features interfere with each other. When feature $A$ is active, it creates a spurious signal along feature $B$'s direction (and vice versa).

The key insight is that if features are **sparse** (rarely active simultaneously), the expected interference cost is low, making superposition worthwhile.

---

## Why Superposition Arises

Superposition emerges naturally when two conditions are met:

### 1. More Features Than Dimensions

If a model needs to represent $n$ features but only has $d$ dimensions (where $n > d$), it cannot assign each feature an orthogonal direction. It must either:
- Represent only $d$ features (ignoring the rest), or
- Use superposition to represent more than $d$ features at the cost of some interference.

### 2. Feature Sparsity

If features are **sparse** (each feature is active on only a small fraction of inputs), the expected interference is low because the probability that two interfering features are simultaneously active is the product of their individual activation probabilities:

$$P(\text{interference between } i \text{ and } j) = P(\text{feature } i \text{ active}) \times P(\text{feature } j \text{ active})$$

When $P(\text{active}) = 0.05$, the probability of simultaneous activation is only $0.0025$, making superposition efficient.

### The Mathematical Framework

For a feature with importance $I_i$ and activation probability $p$, the benefit of representing it is approximately:

$$\text{benefit}_i \approx I_i \cdot \|w_i\|^2$$

And the cost of interference with other features is:

$$\text{cost}_i \approx p \cdot \sum_{j \neq i} I_j \cdot (w_i \cdot w_j)^2$$

The network learns to balance these terms, representing features in superposition when the benefit outweighs the interference cost.

---

## Toy Models of Superposition

This framework implements the toy model from Anthropic's "Toy Models of Superposition" paper (Elhage et al., 2022). The model is a simple ReLU autoencoder:

$$\hat{x} = W^T \cdot \text{ReLU}(W \cdot x + b) + b_{\text{out}}$$

where $x \in \mathbb{R}^n$ is a sparse feature vector and $W \in \mathbb{R}^{d \times n}$ with $d < n$.

### Training a Toy Model

```python
from mech_interp.superposition import ToyModelSuperposition

# Create a toy model: 20 features in 5 dimensions
model = ToyModelSuperposition(
    n_features=20,
    d_hidden=5,
    feature_probability=0.05,  # Each feature active 5% of the time
)

# Train on synthetic sparse data
losses = model.train_model(n_steps=10000, batch_size=256, lr=1e-3)
```

### Importance Weighting

Features have exponentially decaying importance by default ($I_i = 0.9^i$), which creates a rich structure where the model must decide which features get dedicated dimensions versus superposition:

```python
import torch

# Custom importance weights
importance = torch.tensor([1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.01])
model = ToyModelSuperposition(
    n_features=8,
    d_hidden=3,
    feature_probability=0.05,
    importance=importance,
)
```

### Analyzing the Trained Model

```python
from mech_interp.superposition.toy_model import SuperpositionMetrics

# Analyze superposition properties
metrics: SuperpositionMetrics = model.analyze()

print(f"Features: {metrics.n_features}, Dimensions: {metrics.d_hidden}")
print(f"Features represented: {metrics.n_represented} / {metrics.n_features}")
print(f"Feature norms: {metrics.feature_norms}")
print(f"Dimensionality per feature: {metrics.dimensionality}")
print(f"Final loss: {metrics.final_loss:.6f}")

# Interference matrix: pairwise interference between features
# High values indicate features that interfere with each other
print(f"Max interference: {metrics.interference_matrix.max():.4f}")
```

---

## Feature Geometry

Feature geometry analysis reveals how features are organized in the representation space: how many effective dimensions each feature uses, how much features interfere with each other, and whether representing each feature provides a net benefit.

### Effective Dimensionality

The **effective dimensionality** of a feature measures how many dimensions it occupies:

$$d_i = \frac{\|w_i\|^4}{\sum_j (w_i \cdot w_j)^2}$$

- $d_i \approx 1$: The feature has a dedicated dimension (**monosemantic**).
- $d_i < 1$: The feature is in superposition, sharing dimensions with others.
- $d_i \approx 0$: The feature is barely represented.

```python
from mech_interp.superposition import FeatureGeometry

W = model.W.data  # (d_hidden, n_features)

# Compute dimensionality per feature
dimensionality = FeatureGeometry.compute_dimensionality(W)
print(f"Dimensionality: {dimensionality}")  # (n_features,)
```

### Interference Measurement

Interference quantifies how much features overlap:

```python
# Pairwise interference (squared cosine similarity)
interference = FeatureGeometry.compute_interference(W)
# Shape: (n_features, n_features), diagonal is zero

# Full geometric analysis
from mech_interp.superposition.geometry import GeometryAnalysis

analysis: GeometryAnalysis = FeatureGeometry.analyze(
    W,
    importance=model.importance,
    sparsity=model.feature_probability,
)

print(f"Mean interference: {analysis.mean_interference:.4f}")
print(f"Max interference: {analysis.max_interference:.4f}")
print(f"Effective dimensions: {analysis.effective_dimensions}")
print(f"Feature benefits: {analysis.feature_benefit}")
```

### Feature Benefit Analysis

The **net benefit** of representing each feature balances reconstruction benefit against interference cost:

$$\text{benefit}_i = I_i \cdot \|w_i\|^2 - p \cdot \sum_{j \neq i} I_j \cdot (w_i \cdot w_j)^2$$

Features with positive benefit are worth representing; those with negative benefit cause more harm through interference than they provide through reconstruction.

```python
benefit = FeatureGeometry.compute_feature_benefit(W, importance, sparsity=0.05)
# Features with negative benefit should ideally not be represented
```

### Measuring Superposition in Real Networks

The `InterferenceMeasurer` class provides tools for measuring superposition in trained neural networks:

```python
from mech_interp.superposition import InterferenceMeasurer

# Compute overall superposition score
score = InterferenceMeasurer.compute_superposition_score(W)
# 0 = no superposition (orthogonal features), higher = more superposition

# Find highly interfering feature pairs
pairs = InterferenceMeasurer.find_interfering_pairs(W, threshold=0.1)
for feat_i, feat_j, interference_val in pairs:
    print(f"Features {feat_i} and {feat_j}: interference = {interference_val:.4f}")

# Measure neuron polysemanticity
polysemanticity = InterferenceMeasurer.measure_neuron_polysemanticity(W, threshold=0.1)
# (d_hidden,) -- number of features each hidden neuron responds to
```

---

## Phase Transitions

One of the most striking findings from the toy model research is that superposition exhibits **phase transitions**: as sparsity increases, the model's strategy shifts discretely between different representation regimes.

### The Monosemantic-Polysemantic Transition

At **low sparsity** (features frequently active):
- Interference cost is high (many features active simultaneously).
- The model uses **dedicated dimensions** for the top-$d$ most important features.
- Less important features are not represented at all.
- Neurons are **monosemantic**.

At **high sparsity** (features rarely active):
- Interference cost is low.
- The model can represent **many more features** than it has dimensions.
- Features are encoded as non-orthogonal directions.
- Neurons become **polysemantic**.

The transition between these regimes is **sharp**, not gradual -- there is a critical sparsity level at which superposition suddenly becomes favorable.

### Feature-Level Transitions

Individual features also undergo phase transitions. As sparsity increases:

1. **Not represented** ($\|w_i\| \approx 0$): The feature is too unimportant relative to its interference cost.
2. **Superposition** ($0 < d_i < 1$): The feature shares dimensions with others.
3. **Dedicated** ($d_i \approx 1$): The feature has its own dimension.

### Geometric Structure

In the superposition regime, features organize into specific geometric structures:
- **Antipodal pairs**: Two features share a dimension by pointing in opposite directions.
- **Regular polytopes**: Multiple features arrange as vertices of regular geometric shapes (triangles, pentagons, etc.) that maximize the minimum angle between any pair.

### Exploring Phase Transitions

```python
import torch

# Sweep over sparsity levels to observe phase transitions
for prob in [0.5, 0.2, 0.1, 0.05, 0.01, 0.001]:
    model = ToyModelSuperposition(
        n_features=20,
        d_hidden=5,
        feature_probability=prob,
    )
    model.train_model(n_steps=10000, verbose=False)
    metrics = model.analyze()
    score = InterferenceMeasurer.compute_superposition_score(model.W.data)
    print(f"p={prob:.3f}: represented={metrics.n_represented}, "
          f"superposition_score={score:.4f}")
```

---

## Implications for Interpretability

### The Interpretability Challenge

Superposition is the fundamental reason why neural networks are difficult to interpret:

1. **No neuron-feature correspondence**: Because features are distributed across neurons (and neurons respond to multiple features), examining individual neurons does not reveal individual features.

2. **The curse of dimensionality**: In a $d$-dimensional space, there can be exponentially many (in $d$) nearly-orthogonal directions. A network could potentially represent an exponential number of features in superposition.

3. **Feature splitting**: The same semantic concept may be split across multiple SAE features that capture different aspects or activation ranges.

### Sparse Autoencoders as a Solution

Sparse autoencoders (SAEs) are the primary tool for "resolving" superposition. An SAE with a much larger number of latent dimensions ($d_{\text{SAE}} \gg d_{\text{model}}$) can learn to decompose the superimposed representation into individual features:

$$\text{activations} \xrightarrow{\text{SAE encoder}} \text{sparse features} \xrightarrow{\text{SAE decoder}} \text{reconstructed activations}$$

The sparsity constraint on the SAE features encourages each latent to correspond to a single interpretable feature.

### Open Questions

- **How much superposition?**: How many features do real-world models represent in superposition? Is it a small multiple of $d_{\text{model}}$ or exponentially many?
- **Computation in superposition**: Can models perform meaningful computation on features that are in superposition, or do they need to "extract" features into dedicated dimensions before operating on them?
- **Interference effects**: How does superposition-induced interference affect model behavior? Does it explain certain failure modes?

---

## API Reference

### `ToyModelSuperposition(n_features, d_hidden, feature_probability=0.05, importance=None)`

Toy model of superposition: a ReLU autoencoder that learns to represent sparse features in fewer dimensions.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_features` | `int` | -- | Number of input features |
| `d_hidden` | `int` | -- | Hidden dimension (< n_features for superposition) |
| `feature_probability` | `float` | `0.05` | Probability each feature is active |
| `importance` | `Tensor \| None` | `None` | Per-feature importance (default: exponential decay) |

| Method | Description |
|--------|-------------|
| `forward(x)` | Encode and decode: `(batch, n_features) -> (batch, n_features)` |
| `compute_loss(x)` | Importance-weighted MSE loss |
| `train_model(n_steps, batch_size, lr, verbose)` | Train on synthetic data. Returns loss history. |
| `analyze()` | Returns `SuperpositionMetrics` with norms, interference, dimensionality |

### `FeatureGeometry`

Static methods for analyzing feature geometry.

| Method | Description |
|--------|-------------|
| `compute_dimensionality(W)` | Effective dimensionality per feature. Returns `(n_features,)` tensor. |
| `compute_interference(W)` | Pairwise interference (squared cosine similarity). Returns `(n, n)` tensor. |
| `compute_feature_benefit(W, importance, sparsity)` | Net benefit of representing each feature. Returns `(n_features,)` tensor. |
| `analyze(W, importance, sparsity)` | Full analysis. Returns `GeometryAnalysis` dataclass. |

### `InterferenceMeasurer`

Tools for measuring interference and superposition in trained networks.

| Method | Description |
|--------|-------------|
| `measure_pairwise(W, feature_indices=None)` | Pairwise interference matrix. Returns `(n, n)` tensor. |
| `compute_superposition_score(W)` | Overall superposition score. Returns `float`. |
| `find_interfering_pairs(W, threshold=0.1)` | Feature pairs with high interference. Returns `List[Tuple[int, int, float]]`. |
| `measure_neuron_polysemanticity(W, threshold=0.1)` | Number of features per neuron. Returns `(d_hidden,)` tensor. |

---

## References

1. **Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., ... & Olah, C. (2022).** "Toy Models of Superposition." *Transformer Circuits Thread.* https://transformer-circuits.pub/2022/toy_model/index.html

2. **Elhage, N., Hume, T., Olsson, C., et al. (2022).** "Softmax Linear Units." *Transformer Circuits Thread.* https://transformer-circuits.pub/2022/solu/index.html

3. **Bricken, T., Templeton, A., Batson, J., Chen, B., Jermyn, A., Conerly, T., ... & Olah, C. (2023).** "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning." *Transformer Circuits Thread.* https://transformer-circuits.pub/2023/monosemantic-features

4. **Templeton, A., Conerly, T., Marcus, J., Lindsey, J., Bricken, T., Chen, B., ... & Olah, C. (2024).** "Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet." *Anthropic Research.* https://transformer-circuits.pub/2024/scaling-monosemanticity
