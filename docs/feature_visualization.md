# Feature Visualization Techniques

This document covers the visualization tools provided by the framework for understanding model internals: attention patterns, SAE features, discovered circuits, and activation distributions.

---

## Table of Contents

1. [Max-Activating Dataset Examples](#max-activating-dataset-examples)
2. [Feature Dashboards](#feature-dashboards)
3. [Activation Statistics and Dead Features](#activation-statistics-and-dead-features)
4. [Attention Pattern Visualization](#attention-pattern-visualization)
5. [Circuit Visualization](#circuit-visualization)
6. [Activation Distribution Visualization](#activation-distribution-visualization)
7. [API Reference](#api-reference)

---

## Max-Activating Dataset Examples

The most direct way to understand what an SAE feature represents is to find the **dataset examples that maximally activate it**. By examining these examples, researchers can identify the common pattern or concept the feature has learned to detect.

### Finding Max-Activating Examples

```python
from mech_interp.sae import FeatureAnalyzer, StandardSAE

# Assume we have a trained SAE and a dataset of model activations
analyzer = FeatureAnalyzer(trained_sae)

# Find the top 10 most activating examples for feature #42
top_examples = analyzer.get_max_activating_examples(
    activations,       # (n_samples, d_model) or (n_samples, seq_len, d_model)
    feature_idx=42,
    k=10,
    token_ids=tokens,  # Optional: include token context
)

for example in top_examples:
    print(f"Activation: {example.activation_value:.4f}")
    print(f"Position: {example.position}, Batch: {example.batch_idx}")
    if example.token_ids:
        print(f"Context: {example.token_ids}")
    print()
```

### Interpreting Max-Activating Examples

When examining max-activating examples:

- **Look for common patterns**: What do the top examples share? Is it a specific word, syntactic construction, semantic concept, or positional pattern?
- **Check the activation position**: The feature may activate on a specific token within a larger pattern (e.g., on the verb in subject-verb agreement constructions).
- **Compare high and low activations**: How do the top examples differ from random examples or examples with zero activation?

---

## Feature Dashboards

Feature dashboards provide a comprehensive single-view summary of a feature's behavior across a dataset.

### Plotting a Feature Dashboard

```python
from mech_interp.visualization import plot_feature_dashboard

# Get feature activations across a dataset
features = trained_sae.encode(activations)
feature_acts = features[:, 42]  # Activations for feature #42

# Plot the dashboard
fig = plot_feature_dashboard(
    feature_acts,
    feature_idx=42,
    title="Feature #42: Past Tense Verbs",
    save_path="feature_42_dashboard.png",
)
```

The dashboard displays three panels:

1. **Activation Distribution** (left): Histogram of activation values when the feature is active (non-zero). Shows whether the feature has a clean, unimodal distribution or multi-modal behavior.

2. **Firing Pattern** (center): Binary plot showing when the feature fires across the first 200 samples. Reveals whether activation is bursty, periodic, or random.

3. **Statistics** (right): Key metrics including:
   - Feature index
   - Firing rate (fraction of inputs where active)
   - Mean activation (when active)
   - Maximum activation
   - Standard deviation (when active)

### Feature Density Distribution

To understand the overall health and behavior of an SAE, plot the distribution of firing rates across all features:

```python
from mech_interp.visualization import plot_feature_density

# Compute firing rates for all features
firing_rates = analyzer.compute_feature_density(activations)

# Plot the distribution
fig = plot_feature_density(
    firing_rates,
    title="Feature Density Distribution",
    save_path="feature_density.png",
)
```

This plot shows:
- **Linear scale histogram** (left): Distribution of firing rates, with a red dashed line at the "dead feature" threshold ($10^{-5}$).
- **Log scale histogram** (right): Same distribution on a log scale, which better reveals the spread of firing rates.
- **Title**: Reports the number of dead features out of the total.

---

## Activation Statistics and Dead Features

### Computing Feature Statistics

```python
from mech_interp.sae.analysis import FeatureStats

# Compute statistics for all features
stats = analyzer.compute_feature_stats(activations)

for s in stats[:5]:
    print(f"Feature {s.feature_idx}: "
          f"firing_rate={s.firing_rate:.4f}, "
          f"mean_active={s.mean_active_value:.4f}, "
          f"max={s.max_activation:.4f}")
```

### Dead Feature Detection

**Dead features** are SAE latents that never (or almost never) activate. They represent wasted capacity in the dictionary.

```python
# Find dead features (firing rate below threshold)
dead_features = analyzer.find_dead_features(activations, threshold=1e-6)
print(f"Dead features: {len(dead_features)} / {trained_sae.cfg.d_sae}")
print(f"Dead feature indices: {dead_features[:20]}...")
```

### Feature Correlation Analysis

Features that are highly correlated may be redundant or may represent related concepts:

```python
# Compute pairwise correlation between feature activations
correlation = analyzer.compute_feature_correlation(
    activations,
    top_k_features=100,  # Only compute for the 100 most active features
)
# Shape: (100, 100) correlation matrix
```

---

## Attention Pattern Visualization

### Single Head Heatmap

```python
from mech_interp.visualization import plot_attention_pattern
from mech_interp.attention import get_attention_pattern

# Get attention pattern for a specific head
pattern = get_attention_pattern(model, tokens, layer=5, head=3)

# Plot as a heatmap
fig = plot_attention_pattern(
    pattern,                          # (batch, seq_q, seq_k) or (seq_q, seq_k)
    tokens=["The", "cat", "sat", "on", "the", "mat"],  # Optional token labels
    title="L5H3 Attention Pattern",
    figsize=(8, 8),
    save_path="attention_L5H3.png",
)
```

The heatmap uses a blue color scale where darker blue indicates higher attention weight. When token labels are provided, they appear on both axes for easy interpretation.

If the pattern has a batch dimension, it is averaged across the batch before plotting.

### Multi-Head Grid

```python
from mech_interp.visualization import plot_attention_heads
from mech_interp.attention import extract_attention_patterns

# Extract patterns for all heads in layers 0-2
patterns = extract_attention_patterns(model, tokens, layers=[0, 1, 2])

# Plot all heads in a grid
fig = plot_attention_heads(
    patterns,
    n_cols=4,
    figsize_per_head=(3, 3),
    save_path="attention_grid.png",
)
```

This creates a grid of small heatmaps, one per head, labeled as `L{layer}H{head}`. Useful for getting a quick overview of all heads' behavior.

---

## Circuit Visualization

### Plotting a Discovered Circuit

After running circuit discovery (ACDC or manual analysis), visualize the resulting circuit as a directed graph:

```python
from mech_interp.visualization import plot_circuit

# Assume `circuit` is a Circuit object from circuit discovery
fig = plot_circuit(
    nodes=circuit.nodes,
    edges=circuit.edges,
    node_scores=circuit.node_scores,
    edge_scores=circuit.edge_scores,
    title="IOI Circuit in GPT-2 Small",
    figsize=(14, 10),
    save_path="ioi_circuit.png",
)
```

The visualization:
- **Nodes** are colored by importance score (yellow-orange-red scale).
- **Edges** are colored by attribution score (blue scale) with thickness proportional to importance.
- **Labels** are shortened hook point names for readability (e.g., `blocks.0.attn.hook_result` becomes `L0.A.result`).
- **Layout** is organized by layer (top to bottom).

### Full Computation Graph

Visualize the complete computation graph of a transformer, optionally highlighting specific components:

```python
from mech_interp.visualization import plot_computation_graph

fig = plot_computation_graph(
    model.cfg,
    highlighted_nodes={"L5.attn", "L7.mlp"},
    title="GPT-2 Small Computation Graph",
    save_path="computation_graph.png",
)
```

Highlighted nodes appear in gold; others in light blue.

---

## Activation Distribution Visualization

### Activation Histograms

Plot the distribution of activation values at any point in the network:

```python
from mech_interp.visualization import plot_activation_distribution

# Get activations at a specific layer
_, cache = model.run_with_cache(tokens)
activations = cache["blocks.5.hook_resid_post"]

fig = plot_activation_distribution(
    activations,
    title="Layer 5 Residual Stream Distribution",
    save_path="activations_L5.png",
)
```

This shows two panels:
- **Histogram** (left): Density plot of all activation values.
- **Sorted activations** (right): All values sorted from smallest to largest, revealing the shape of the distribution.

### Layer-by-Layer Activation Norms

Track how activation statistics change across layers:

```python
from mech_interp.visualization import plot_layer_activations

# Cache all residual stream activations
_, cache = model.run_with_cache(tokens)

# Plot norms across layers
fig = plot_layer_activations(
    cache,
    metric="norm",   # "norm", "mean", or "std"
    title="Residual Stream Norms Across Layers",
    save_path="layer_norms.png",
)
```

### Residual Stream Norm Trajectory

```python
from mech_interp.visualization.activation_viz import plot_residual_stream_norms

# Compute norms at each layer
norms = []
for layer in range(model.cfg.n_layers):
    resid = cache[f"blocks.{layer}.hook_resid_post"]
    norms.append(resid.norm(dim=-1).mean().item())

fig = plot_residual_stream_norms(
    norms,
    labels=[f"L{i}" for i in range(model.cfg.n_layers)],
    title="Residual Stream Growth",
    save_path="resid_norms.png",
)
```

---

## API Reference

### Attention Visualization

#### `plot_attention_pattern(pattern, tokens=None, title="Attention Pattern", figsize=(8, 8), save_path=None)`

Plot a single attention pattern as a heatmap.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `pattern` | `Tensor` | -- | `(seq_q, seq_k)` or `(batch, seq_q, seq_k)` attention weights |
| `tokens` | `List[str] \| None` | `None` | Token labels for axes |
| `title` | `str` | `"Attention Pattern"` | Plot title |
| `figsize` | `Tuple[int, int]` | `(8, 8)` | Figure size |
| `save_path` | `str \| None` | `None` | Path to save the figure |

**Returns**: `matplotlib.Figure`

#### `plot_attention_heads(patterns, n_cols=4, figsize_per_head=(3, 3), save_path=None)`

Plot attention patterns for multiple heads in a grid.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `patterns` | `Dict[Tuple[int, int], Tensor]` | -- | `(layer, head)` to pattern mapping |
| `n_cols` | `int` | `4` | Columns in the grid |
| `figsize_per_head` | `Tuple[float, float]` | `(3, 3)` | Size per subplot |
| `save_path` | `str \| None` | `None` | Path to save |

**Returns**: `matplotlib.Figure`

### Feature Visualization

#### `plot_feature_dashboard(feature_activations, feature_idx, title=None, figsize=(12, 4), save_path=None)`

Plot a dashboard for a single SAE feature showing activation distribution, firing pattern, and statistics.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `feature_activations` | `Tensor` | -- | `(n_samples,)` activation values |
| `feature_idx` | `int` | -- | Feature index |
| `title` | `str \| None` | `None` | Title override |
| `figsize` | `Tuple[int, int]` | `(12, 4)` | Figure size |
| `save_path` | `str \| None` | `None` | Path to save |

**Returns**: `matplotlib.Figure`

#### `plot_feature_density(firing_rates, title="Feature Density Distribution", figsize=(10, 5), save_path=None)`

Plot the distribution of feature firing rates across all features.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `firing_rates` | `Tensor` | -- | `(d_sae,)` per-feature firing rates |
| `title` | `str` | `"Feature Density Distribution"` | Title |
| `figsize` | `Tuple[int, int]` | `(10, 5)` | Figure size |
| `save_path` | `str \| None` | `None` | Path to save |

**Returns**: `matplotlib.Figure`

### Circuit Visualization

#### `plot_circuit(nodes, edges, node_scores=None, edge_scores=None, title="Discovered Circuit", figsize=(14, 10), save_path=None)`

Plot a circuit as a directed graph. Requires `networkx`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `nodes` | `Set[str]` | -- | Set of node names |
| `edges` | `Set[Tuple[str, str]]` | -- | Set of directed edges |
| `node_scores` | `Dict[str, float] \| None` | `None` | Node importance scores |
| `edge_scores` | `Dict[Tuple, float] \| None` | `None` | Edge importance scores |
| `title` | `str` | `"Discovered Circuit"` | Title |
| `figsize` | `Tuple[int, int]` | `(14, 10)` | Figure size |
| `save_path` | `str \| None` | `None` | Path to save |

**Returns**: `matplotlib.Figure`

#### `plot_computation_graph(model_cfg, highlighted_nodes=None, title="Full Computation Graph", figsize=(16, 12), save_path=None)`

Plot the full computation graph of a transformer model.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_cfg` | `TransformerConfig` | -- | Model configuration |
| `highlighted_nodes` | `Set[str] \| None` | `None` | Nodes to highlight in gold |
| `title` | `str` | `"Full Computation Graph"` | Title |
| `figsize` | `Tuple[int, int]` | `(16, 12)` | Figure size |
| `save_path` | `str \| None` | `None` | Path to save |

**Returns**: `matplotlib.Figure`

### Activation Visualization

#### `plot_activation_distribution(activations, title="Activation Distribution", figsize=(10, 5), save_path=None)`

Plot the distribution of activation values as a histogram and sorted curve.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `activations` | `Tensor` | -- | Activation tensor (any shape, flattened internally) |
| `title` | `str` | `"Activation Distribution"` | Title |
| `figsize` | `Tuple[int, int]` | `(10, 5)` | Figure size |
| `save_path` | `str \| None` | `None` | Path to save |

**Returns**: `matplotlib.Figure`

#### `plot_layer_activations(cache, metric="norm", title="Activation Norms Across Layers", figsize=(12, 5), save_path=None)`

Plot activation statistics across layers from an `ActivationCache`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `cache` | `Dict[str, Tensor]` | -- | Cache with residual stream activations |
| `metric` | `str` | `"norm"` | Metric: `"norm"`, `"mean"`, or `"std"` |
| `title` | `str` | -- | Title |
| `figsize` | `Tuple[int, int]` | `(12, 5)` | Figure size |
| `save_path` | `str \| None` | `None` | Path to save |

**Returns**: `matplotlib.Figure`

#### `plot_residual_stream_norms(norms, labels=None, title="Residual Stream Norms Across Layers", figsize=(10, 5), save_path=None)`

Plot residual stream L2 norms across layers as a line chart.

**Returns**: `matplotlib.Figure`
