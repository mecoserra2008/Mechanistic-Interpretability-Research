# Induction Heads & In-Context Learning

Induction heads are attention heads that implement a **match-and-copy** mechanism: given a pattern like `[A][B] ... [A]`, an induction head predicts `[B]`. They are believed to be a primary mechanism underlying in-context learning in transformer language models.

This document describes the theory behind induction heads, how to detect and analyze them using this framework, and the key research behind these discoveries.

---

## Table of Contents

1. [What Are Induction Heads?](#what-are-induction-heads)
2. [The Two-Layer Induction Circuit](#the-two-layer-induction-circuit)
3. [How Induction Heads Enable In-Context Learning](#how-induction-heads-enable-in-context-learning)
4. [Detection Methodology](#detection-methodology)
5. [QK Composition Between Head Pairs](#qk-composition-between-head-pairs)
6. [Phase Transitions During Training](#phase-transitions-during-training)
7. [API Reference](#api-reference)
8. [References](#references)

---

## What Are Induction Heads?

An **induction head** is an attention head that implements a simple but powerful pattern-completion algorithm. When the model has previously seen a bigram `[A][B]` somewhere in the context, and later encounters token `[A]` again, the induction head attends back to the token *following* the first `[A]` (i.e., `[B]`) and copies it to the current position. This enables the model to predict `[B]` as the next token.

Formally, for a repeated sequence `[A][B] ... [A]`, the induction head:

1. **Matches**: The query at the current position (the second `[A]`) matches the key at the position of the first `[A]`.
2. **Copies**: The OV (output-value) circuit copies the token `[B]` from the position after the first `[A]` to the current output.

The critical insight is that the induction head does not attend to the matching token `[A]` itself, but rather to the position *one step after* `[A]` -- the token it wants to copy.

### Mathematical Formulation

For an attention head with weight matrices $W_Q$, $W_K$, $W_V$, $W_O$:

- **QK circuit** (what to attend to): $W_{QK} = W_Q^T W_K$
- **OV circuit** (what to copy): $W_{OV} = W_V W_O$

The induction head's QK circuit is configured to produce high attention scores when the query (at position of the second `[A]`) and the key (at the position after the first `[A]`) are aligned through a previous-token head's output.

---

## The Two-Layer Induction Circuit

Induction heads cannot exist in a single-layer transformer. They require a **two-layer circuit** consisting of two cooperating heads:

### Layer 1: Previous-Token Head

The **previous-token head** attends from position $i+1$ to position $i$ for every position. Its OV circuit copies information from position $i$ into the residual stream at position $i+1$. After this head runs, each position in the residual stream contains information about both the current token and the previous token.

**Detection criterion**: High average attention weight on the immediately preceding position (the subdiagonal of the attention matrix).

### Layer 2: Induction Head

The **induction head** in a later layer uses its QK circuit to match the *current* token against information written by the previous-token head. Because the previous-token head has moved token `[A]`'s information to position $i_{A}+1$ (where `[B]` lives), the induction head's query for the second `[A]` matches the key at the position of `[B]`, and the OV circuit copies `[B]` to the output.

### The Complete Circuit

```
Sequence: ... [A] [B] ... [A] [?]

Step 1 (Previous-token head, Layer L):
  Position of [B] now contains info about [A]
  (because the prev-token head wrote [A]'s info here)

Step 2 (Induction head, Layer L+k):
  Query at second [A] matches key at [B]'s position
  (because [B]'s position contains [A]'s info from Step 1)
  OV circuit copies [B] to output --> predicts [B]
```

This composition through the residual stream is called **QK composition**: the induction head's QK circuit composes with the previous-token head's OV circuit.

---

## How Induction Heads Enable In-Context Learning

In-context learning (ICL) is the ability of language models to adapt their behavior based on examples provided in the prompt, without any parameter updates. Olsson et al. (2022) present strong evidence that induction heads are a primary mechanism for ICL:

1. **Temporal correlation**: Induction heads form during a specific phase of training. The formation of induction heads coincides precisely with a sharp decrease in in-context learning loss.

2. **Causal evidence**: Ablating induction heads significantly degrades in-context learning performance, while ablating other heads has much less effect.

3. **Generality**: The match-and-copy algorithm generalizes beyond exact token repetition. Through the composition of multiple heads and the learned embedding space, induction-like circuits can perform fuzzy matching on semantic features, not just exact tokens.

4. **Scaling**: Induction heads appear in models across a wide range of sizes, from 2-layer attention-only models to large-scale transformers.

### Beyond Simple Copying

While the simplest induction heads perform literal token copying, the mechanism generalizes:

- **Fuzzy induction**: Matching on semantic similarity rather than exact tokens
- **Translation induction**: `[English word][French word] ... [English word] -> [French word]`
- **Pattern completion**: Completing abstract patterns, not just bigram repetitions

---

## Detection Methodology

### Repeated Sequence Test

The primary detection method uses repeated random sequences. Given a sequence of the form `[A B C D ... A B C D ...]`:

1. Run the model and extract attention patterns for each head.
2. For each head, measure how much attention goes from position $i$ in the second half to position $i - L + 1$ in the first half (where $L$ is the length of the unique segment).
3. Heads with high scores on this metric are classified as induction heads.

```python
from mech_interp.induction_heads import detect_induction_heads

# Detect induction heads with default parameters
induction_heads = detect_induction_heads(model, seq_len=50, n_samples=10, threshold=0.4)

# Returns list of (layer, head, score) tuples, sorted by score descending
for layer, head, score in induction_heads:
    print(f"L{layer}H{head}: induction score = {score:.3f}")
```

### Induction Score

The **induction score** quantifies how strongly a head exhibits induction behavior:

$$\text{induction\_score} = \frac{1}{L} \sum_{i=L}^{2L-1} \text{attn}[i, i - L + 1]$$

where $L$ is the length of the unique segment, and $\text{attn}[i, j]$ is the attention from query position $i$ to key position $j$.

```python
from mech_interp.induction_heads import compute_induction_score

# Compute score for a specific head's attention pattern
score = compute_induction_score(attention_pattern, half_seq_len=50)
```

### Prefix Matching Score

A related metric measures whether a head attends to the *matching* token itself (position $i - L$) rather than the one after it. This identifies **prefix-matching heads**:

```python
from mech_interp.induction_heads import compute_induction_score, compute_prefix_matching_score
from mech_interp.induction_heads.scoring import compute_copying_score

# Compare the three scores for a head
induction = compute_induction_score(pattern, half_seq_len)
prefix_match = compute_prefix_matching_score(pattern, half_seq_len)
copying = compute_copying_score(model, tokens, layer=1, head=3)
```

### Previous-Token Head Detection

```python
from mech_interp.induction_heads.detection import detect_previous_token_heads

prev_heads = detect_previous_token_heads(model, seq_len=50, threshold=0.4)
for layer, head, score in prev_heads:
    print(f"L{layer}H{head}: prev-token score = {score:.3f}")
```

---

## QK Composition Between Head Pairs

The induction circuit works through **QK composition**: the induction head's queries attend to keys that were written by the previous-token head's OV circuit. We can measure the strength of this composition:

$$\text{composition\_score} = \frac{\| W_Q^{(\text{ind})T} \cdot W_{OV}^{(\text{prev})} \cdot W_K^{(\text{ind})} \|_F}{\sqrt{d_{\text{head}}^2}}$$

This score quantifies how much the induction head's QK circuit is influenced by the previous-token head's output.

```python
from mech_interp.induction_heads import analyze_induction_circuit

circuit = analyze_induction_circuit(
    model,
    seq_len=50,
    n_samples=10,
    induction_threshold=0.4,
    prev_token_threshold=0.4,
)

# Print the full circuit analysis
print(circuit.summary())

# Get the strongest previous-token -> induction head pair
strongest = circuit.get_strongest_circuit()
print(f"Strongest circuit: {strongest}")

# Access composition scores between all head pairs
for (pt, ind), score in circuit.composition_scores.items():
    print(f"L{pt[0]}H{pt[1]} -> L{ind[0]}H{ind[1]}: composition = {score:.4f}")
```

---

## Phase Transitions During Training

A striking finding from Olsson et al. (2022) is that induction heads emerge during a **phase transition** in training:

1. **Before the transition**: The model has low in-context learning ability. Loss on repeated tokens is high. No heads exhibit significant induction scores.

2. **During the transition**: Over a relatively short training window, induction heads suddenly form. This is visible as a sharp increase in induction scores for specific heads.

3. **After the transition**: In-context learning loss drops sharply. The model can now predict repeated patterns.

This phase transition:
- Occurs at roughly the same point regardless of model size (measured in training tokens)
- Is accompanied by a "bump" in overall training loss (the model temporarily gets worse before getting better, as it reorganizes its internal representations)
- Appears to be a discrete shift in the model's computational strategy

### Monitoring Phase Transitions

You can track induction head formation during training by periodically computing induction scores:

```python
from mech_interp.induction_heads import detect_induction_heads

# During a training loop
for step in range(total_steps):
    # ... training step ...

    if step % eval_interval == 0:
        heads = detect_induction_heads(model, threshold=0.1)
        max_score = heads[0][2] if heads else 0.0
        print(f"Step {step}: max induction score = {max_score:.3f}")
```

---

## API Reference

### `detect_induction_heads(model, seq_len=50, n_samples=10, threshold=0.4, vocab_size=None)`

Detect induction heads by testing on repeated random sequences.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | `HookedTransformer` | -- | The model to analyze |
| `seq_len` | `int` | `50` | Length of the unique segment |
| `n_samples` | `int` | `10` | Number of random test sequences |
| `threshold` | `float` | `0.4` | Minimum score to classify as induction head |
| `vocab_size` | `int \| None` | `None` | Vocabulary size (defaults to model's d_vocab) |

**Returns**: `List[Tuple[int, int, float]]` -- (layer, head, score) tuples sorted by descending score.

### `compute_induction_score(attention_pattern, half_seq_len)`

Compute the induction score for a single head's attention pattern on a repeated sequence.

| Parameter | Type | Description |
|-----------|------|-------------|
| `attention_pattern` | `Tensor` | `(batch, seq_q, seq_k)` attention weights |
| `half_seq_len` | `int` | Length of the unique segment |

**Returns**: `float` -- Score between 0 and 1.

### `compute_prefix_matching_score(attention_pattern, half_seq_len)`

Compute the prefix matching score (attention to the matching token itself, rather than the token after it).

**Returns**: `float` -- Score between 0 and 1.

### `analyze_induction_circuit(model, seq_len=50, n_samples=10, induction_threshold=0.4, prev_token_threshold=0.4)`

Analyze the complete induction circuit: detect both head types, compute QK composition scores, and map the circuit.

**Returns**: `InductionCircuit` dataclass with fields:
- `previous_token_heads`: `List[Tuple[int, int, float]]`
- `induction_heads`: `List[Tuple[int, int, float]]`
- `composition_scores`: `Dict[Tuple[Tuple[int, int], Tuple[int, int]], float]`

### `InductionCircuit`

Dataclass representing a discovered induction circuit.

| Method | Description |
|--------|-------------|
| `get_strongest_circuit()` | Returns the highest-scoring previous-token/induction head pair |
| `summary()` | Returns a human-readable string summary of the circuit |

---

## References

1. **Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., ... & Olah, C. (2022).** "In-context Learning and Induction Heads." *Transformer Circuits Thread.* https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads

2. **Elhage, N., Nanda, N., Olsson, C., Henighan, T., Joseph, N., Mann, B., ... & Olah, C. (2021).** "A Mathematical Framework for Transformer Circuits." *Transformer Circuits Thread.* https://transformer-circuits.pub/2021/framework/index.html

3. **Nanda, N. (2022).** "TransformerLens." https://github.com/TransformerLensOrg/TransformerLens
