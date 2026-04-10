# Attention Pattern Analysis

This document covers techniques for extracting, interpreting, and analyzing attention patterns in transformer models. Understanding attention heads -- what they attend to (QK circuit) and what information they move (OV circuit) -- is fundamental to mechanistic interpretability.

---

## Table of Contents

1. [Extracting Attention Patterns](#extracting-attention-patterns)
2. [Head Importance via Ablation Studies](#head-importance-via-ablation-studies)
3. [QK Circuit Analysis](#qk-circuit-analysis)
4. [OV Circuit Analysis](#ov-circuit-analysis)
5. [The Full W_E W_OV W_U Circuit](#the-full-w_e-w_ov-w_u-circuit)
6. [Attention Entropy and Pattern Types](#attention-entropy-and-pattern-types)
7. [API Reference](#api-reference)
8. [References](#references)

---

## Extracting Attention Patterns

Attention patterns reveal *where* each head is looking. For a given input, the attention pattern of head $h$ at layer $l$ is a matrix $A^{(l,h)} \in \mathbb{R}^{T \times T}$ where $A^{(l,h)}_{ij}$ is the attention weight from query position $i$ to key position $j$.

### Extracting All Patterns

```python
from mech_interp.attention import extract_attention_patterns

# Extract patterns for all heads across all layers
patterns = extract_attention_patterns(model, tokens)
# patterns is Dict[(layer, head)] -> Tensor of shape (batch, seq_q, seq_k)

# Extract patterns for specific layers only
patterns = extract_attention_patterns(model, tokens, layers=[0, 1, 2])

# Access a specific head's pattern
pattern_L0H3 = patterns[(0, 3)]  # (batch, seq_q, seq_k)
```

### Extracting a Single Head

```python
from mech_interp.attention import get_attention_pattern

# Get pattern for a single head
pattern = get_attention_pattern(model, tokens, layer=0, head=3)
# shape: (batch, seq_q, seq_k)
```

### Interpreting Attention Patterns

When examining attention patterns, keep in mind:

- **Attention is not explanation**: High attention weight does not necessarily mean the head is "using" information from that position. The OV circuit determines what information is actually moved (Jain & Wallace, 2019).
- **Causal masking**: In autoregressive models, position $i$ can only attend to positions $j \leq i$ (the upper triangle is masked).
- **Batch variation**: Patterns can vary significantly across inputs. Always examine patterns across multiple inputs before drawing conclusions.

---

## Head Importance via Ablation Studies

Ablation studies measure how important each head is for a specific task by removing it and measuring the effect on model performance.

### Zero Ablation of Individual Heads

The simplest approach: zero out the output of a head and measure how much a metric changes.

```python
from mech_interp.attention import ablate_head, score_head_importance

# Define a metric function (e.g., logit difference for IOI task)
def logit_diff(logits):
    return logits[0, -1, correct_token] - logits[0, -1, incorrect_token]

# Ablate a single head and measure the effect
change = ablate_head(model, tokens, layer=5, head=3, metric_fn=logit_diff)
# Negative change means the head was helpful for the metric
print(f"Metric change when ablating L5H3: {change:.4f}")
```

### Scoring All Heads

```python
# Score importance of all heads across all layers
importance = score_head_importance(model, tokens, metric_fn=logit_diff)
# importance is Dict[(layer, head)] -> float

# Score only specific layers
importance = score_head_importance(model, tokens, logit_diff, layers=[0, 1, 2])

# Rank heads by absolute importance
from mech_interp.attention.head_importance import rank_heads_by_importance

ranked = rank_heads_by_importance(importance, top_k=10)
for layer, head, score in ranked:
    print(f"L{layer}H{head}: importance = {score:.4f}")
```

### Interpreting Ablation Results

| Metric change | Interpretation |
|---------------|----------------|
| Large negative | Head contributes positively to the metric |
| Near zero | Head is not important for this task |
| Large positive | Head actively hurts the metric (suppression head) |

**Caveats of ablation studies** (Michel et al., 2019):
- Head importance can be redundant: removing one head may not matter if another head compensates.
- The importance score depends on the specific metric and input.
- Zero ablation can produce out-of-distribution activations; consider mean or resample ablation for more principled results.

---

## QK Circuit Analysis

The **QK circuit** determines *what each head attends to*. For head $h$ at layer $l$, the QK circuit is:

$$W_{QK}^{(l,h)} = W_Q^{(l,h)T} \cdot W_K^{(l,h)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$$

This matrix acts on the residual stream: the attention score from position $i$ to position $j$ is proportional to:

$$\text{score}_{ij} = x_i^T \cdot W_{QK} \cdot x_j$$

The **eigendecomposition** of $W_{QK}$ reveals the principal directions that drive attention:
- Large positive eigenvalues correspond to directions where matching query and key increases attention.
- Large negative eigenvalues correspond to directions where matching *decreases* attention.

```python
from mech_interp.attention import analyze_qk_circuit, QKAnalysis

# Analyze the QK circuit of a specific head
qk_result: QKAnalysis = analyze_qk_circuit(model, layer=5, head=3, n_eigenvalues=10)

# Access the full QK matrix
print(f"W_QK shape: {qk_result.W_QK.shape}")  # (d_model, d_model)

# Examine top eigenvalues (principal attending directions)
print(f"Top eigenvalues: {qk_result.eigenvalues}")
print(f"Top eigenvectors shape: {qk_result.eigenvectors.shape}")

# Positional component: how does this head attend based on position?
if qk_result.positional_component is not None:
    # Shape: (n_ctx, n_ctx) -- positional attention bias
    pos_attn = qk_result.positional_component
```

### Interpreting QK Analysis

- **Positional heads**: If the positional component dominates, the head primarily uses position (not content) to determine attention. Examples: previous-token heads, BOS-attending heads.
- **Content heads**: If the eigenvalues of the content-based QK circuit are large, the head matches specific content features between queries and keys.
- **Mixed heads**: Most heads combine positional and content-based attention.

---

## OV Circuit Analysis

The **OV circuit** determines *what information a head moves* from attended-to positions to the current position:

$$W_{OV}^{(l,h)} = W_V^{(l,h)} \cdot W_O^{(l,h)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$$

This matrix transforms the residual stream at attended-to positions before adding it to the current position's residual stream.

```python
from mech_interp.attention import analyze_ov_circuit, OVAnalysis

# Analyze the OV circuit of a specific head
ov_result: OVAnalysis = analyze_ov_circuit(model, layer=5, head=3, n_eigenvalues=10)

# Access the full OV matrix
print(f"W_OV shape: {ov_result.W_OV.shape}")  # (d_model, d_model)

# Copying score: how close is the OV circuit to the identity?
print(f"Copying score: {ov_result.copying_score:.4f}")
# High copying score (~1.0) -> head copies token identity
# Low copying score -> head transforms/projects information

# Eigendecomposition reveals what subspaces the head writes to
print(f"Top eigenvalues: {ov_result.eigenvalues}")
```

### Interpreting OV Analysis

| Copying score | Interpretation |
|---------------|----------------|
| Close to 1.0 | **Copying head**: passes token identity through unchanged |
| Close to 0.0 | **Projecting head**: maps information into a specific subspace |
| Negative | **Negation head**: inverts or suppresses specific directions |

The rank of the OV matrix (distribution of eigenvalues) reveals how much the head compresses information:
- **Full-rank**: The head moves complete residual stream information.
- **Low-rank**: The head selectively moves information along a few directions.

---

## The Full W_E W_OV W_U Circuit

The complete path from input tokens through a head to output logits can be analyzed as a single matrix:

$$\text{Full circuit} = W_E \cdot W_{OV} \cdot W_U \in \mathbb{R}^{d_{\text{vocab}} \times d_{\text{vocab}}}$$

This matrix directly shows how each input token maps to output token predictions through a specific head. The $(i, j)$ entry represents how much attending to token $i$ increases the logit for token $j$.

```python
from mech_interp.attention.qk_ov_analysis import compute_full_ov_circuit

# Compute the full token-to-token mapping through a head
full_circuit = compute_full_ov_circuit(model, layer=5, head=3)
# Shape: (d_vocab, d_vocab)

# Check if this head copies tokens (strong diagonal)
diagonal_strength = full_circuit.diag().mean()
off_diagonal_strength = (full_circuit.sum() - full_circuit.diag().sum()) / (full_circuit.numel() - full_circuit.size(0))
print(f"Diagonal vs off-diagonal: {diagonal_strength:.4f} vs {off_diagonal_strength:.4f}")

# Find which input tokens most strongly predict which output tokens
top_values, top_indices = full_circuit.flatten().topk(10)
for val, idx in zip(top_values, top_indices):
    input_tok = idx // full_circuit.size(1)
    output_tok = idx % full_circuit.size(1)
    print(f"Token {input_tok} -> Token {output_tok}: {val:.4f}")
```

### Use Cases

- **Copying heads**: Strong diagonal in $W_E W_{OV} W_U$ confirms the head copies token identity.
- **Name mover heads**: Off-diagonal structure reveals which tokens a head "moves" (e.g., in the IOI circuit, name mover heads have high values mapping name tokens to themselves).
- **Negative heads**: Negative diagonal entries indicate a head that *suppresses* the attended token's prediction.

---

## Attention Entropy and Pattern Types

### Attention Entropy

The **entropy** of an attention distribution measures how focused or diffuse the head's attention is:

$$H(A_i) = -\sum_j A_{ij} \log A_{ij}$$

```python
from mech_interp.attention.patterns import compute_attention_entropy

patterns = extract_attention_patterns(model, tokens)
entropies = compute_attention_entropy(patterns)

for (layer, head), entropy in sorted(entropies.items()):
    print(f"L{layer}H{head}: entropy = {entropy:.3f}")
```

| Entropy | Interpretation |
|---------|----------------|
| Low (~0) | Highly focused attention (attending to 1-2 positions) |
| Medium | Moderately focused (attending to a few positions) |
| High (~log T) | Diffuse / uniform attention (attending everywhere equally) |

### Common Attention Pattern Types

The framework can automatically classify heads into common pattern types:

```python
from mech_interp.attention.patterns import find_attention_heads_by_pattern

patterns = extract_attention_patterns(model, tokens)

# Find heads that attend to the same position (identity / diagonal pattern)
diagonal_heads = find_attention_heads_by_pattern(patterns, "diagonal", threshold=0.3)

# Find heads that attend to the previous position
previous_heads = find_attention_heads_by_pattern(patterns, "previous", threshold=0.3)

# Find heads that attend heavily to the first token (BOS)
bos_heads = find_attention_heads_by_pattern(patterns, "first", threshold=0.3)
```

#### Pattern Taxonomy

| Pattern | Description | Typical Function |
|---------|-------------|-----------------|
| **Diagonal** | Attends to the same position | Self-attention / identity |
| **Previous** | Attends to position $i-1$ | Previous-token heads (part of induction circuit) |
| **BOS / First** | Attends to position 0 | Default attention / "no-op" heads |
| **Induction** | Attends to token after previous match | In-context learning |
| **Uniform** | Roughly equal attention everywhere | Averaging / global context |
| **Stripe** | Periodic attention pattern | Positional or structural patterns |

---

## API Reference

### `extract_attention_patterns(model, tokens, layers=None)`

Extract attention patterns for all (or specified) heads.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | `HookedTransformer` | -- | Model to analyze |
| `tokens` | `Tensor` | -- | `(batch, seq_len)` input tokens |
| `layers` | `List[int] \| None` | `None` | Layers to extract (None = all) |

**Returns**: `Dict[Tuple[int, int], Tensor]` mapping `(layer, head)` to `(batch, seq_q, seq_k)` patterns.

### `get_attention_pattern(model, tokens, layer, head)`

Get the attention pattern for a single head.

**Returns**: `Tensor` of shape `(batch, seq_q, seq_k)`.

### `score_head_importance(model, tokens, metric_fn, layers=None)`

Score importance of all attention heads via zero ablation.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | `HookedTransformer` | -- | Model to analyze |
| `tokens` | `Tensor` | -- | `(batch, seq_len)` input tokens |
| `metric_fn` | `Callable[[Tensor], Tensor]` | -- | Logits to scalar metric |
| `layers` | `List[int] \| None` | `None` | Layers to test (None = all) |

**Returns**: `Dict[Tuple[int, int], float]` mapping `(layer, head)` to metric change.

### `ablate_head(model, tokens, layer, head, metric_fn)`

Ablate a single head (zero its output) and return the metric change.

**Returns**: `float` -- metric change (ablated - original). Negative means the head was helpful.

### `analyze_qk_circuit(model, layer, head, n_eigenvalues=10)`

Analyze the QK circuit (what queries attend to) via eigendecomposition.

**Returns**: `QKAnalysis` dataclass with fields:
- `layer`, `head`: Head location
- `W_QK`: `Tensor` of shape `(d_model, d_model)`
- `eigenvalues`, `eigenvectors`: Top eigenvalues and eigenvectors
- `positional_component`: `Tensor | None` of shape `(n_ctx, n_ctx)`

### `analyze_ov_circuit(model, layer, head, n_eigenvalues=10)`

Analyze the OV circuit (what information is moved) via eigendecomposition.

**Returns**: `OVAnalysis` dataclass with fields:
- `layer`, `head`: Head location
- `W_OV`: `Tensor` of shape `(d_model, d_model)`
- `eigenvalues`, `eigenvectors`: Top eigenvalues and eigenvectors
- `copying_score`: `float` (1.0 = identity, lower = transformation)

### `compute_full_ov_circuit(model, layer, head)`

Compute the full $W_E \cdot W_{OV} \cdot W_U$ circuit.

**Returns**: `Tensor` of shape `(d_vocab, d_vocab)`.

---

## References

1. **Elhage, N., Nanda, N., Olsson, C., Henighan, T., Joseph, N., Mann, B., ... & Olah, C. (2021).** "A Mathematical Framework for Transformer Circuits." *Transformer Circuits Thread.* https://transformer-circuits.pub/2021/framework/index.html

2. **Michel, P., Levy, O., & Neubig, G. (2019).** "Are Sixteen Heads Really Better than One?" *NeurIPS 2019.* https://arxiv.org/abs/1905.10650

3. **Jain, S., & Wallace, B. C. (2019).** "Attention is not Explanation." *NAACL 2019.* https://arxiv.org/abs/1902.10186

4. **Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2022).** "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small." *ICLR 2023.* https://arxiv.org/abs/2211.00593

5. **Olsson, C., Elhage, N., Nanda, N., et al. (2022).** "In-context Learning and Induction Heads." *Transformer Circuits Thread.* https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads
