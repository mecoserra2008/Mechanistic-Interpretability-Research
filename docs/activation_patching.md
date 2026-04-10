# Activation Patching & Causal Intervention

## Overview

Activation patching is the most fundamental causal intervention technique in mechanistic interpretability. It answers the question: **"Is this component causally important for this behavior?"** by replacing (patching) activations from one forward pass into another and measuring the effect.

## Core Technique: Activation Patching

Also known as **interchange intervention** or **causal mediation analysis**.

### Procedure:
1. Run model on **clean input**, cache activation at target hook point
2. Run model on **corrupt input**, replacing the activation at that hook point with the cached clean value
3. Measure how much the output changes (how much of the clean behavior is restored)

```python
from mech_interp.activation_patching import activation_patch

result = activation_patch(
    model, clean_tokens, corrupt_tokens,
    hook_name="blocks.5.attn.hook_result",
    metric_fn=lambda logits: logits[0, -1, target_token],
)
```

### Systematic Patching

Patch across all components to build a full importance map:

```python
from mech_interp.activation_patching import get_activation_patch_results

results = get_activation_patch_results(
    model, clean_tokens, corrupt_tokens,
    hook_names=model.hook_point_names(),
    metric_fn=metric_fn,
)
# results: dict mapping hook_name -> metric change
```

## Path Patching

Standard patching measures total effect; **path patching** isolates the effect along a specific computational path (sender → receiver).

```python
from mech_interp.activation_patching import path_patch

result = path_patch(
    model, clean_tokens, corrupt_tokens,
    sender_hook="blocks.0.attn.hook_result",
    receiver_hook="blocks.2.attn.hook_q",
    metric_fn=metric_fn,
)
```

## Causal Tracing

Systematic causal tracing across all hook points:

```python
from mech_interp.activation_patching import causal_trace

importance_scores = causal_trace(
    model, tokens,
    corrupt_fn=lambda t: add_noise(t),
    hook_names=hook_names,
    metric_fn=metric_fn,
)
```

## Ablation Methods

- **Zero ablation**: Replace activation with zeros
- **Mean ablation**: Replace with dataset mean
- **Resample ablation**: Replace with activation from random inputs

```python
from mech_interp.activation_patching import zero_ablation, mean_ablation, resample_ablation

effect = zero_ablation(model, tokens, "blocks.0.attn.hook_result", metric_fn)
```

## References

- Vig et al., "Causal Mediation Analysis for Interpreting Neural NLP" (2020)
- Meng et al., "Locating and Editing Factual Associations in GPT" (2022)
- Wang et al., "Interpretability in the Wild: a Circuit for Indirect Object Identification" (2022)
- Geiger et al., "Causal Abstractions of Neural Networks" (2021)
