# Transcoders

## Overview

Transcoders are an alternative to SAEs that map the **input** of a component (typically an MLP layer) to its **output** through a sparse bottleneck, rather than reconstructing activations at a single site. This enables direct feature-to-feature attribution and was shown to produce more interpretable features than SAEs.

## SAEs vs Transcoders

| Aspect | SAE | Transcoder |
|--------|-----|-----------|
| What it learns | Reconstruct activations at one site | Map component input to output |
| Architecture | `act -> encode -> decode -> act_hat` | `mlp_in -> encode -> decode -> mlp_out_hat` |
| Feature attribution | Indirect (requires separate analysis) | Direct (feature → output contribution) |
| Interpretability | Good | Better (per ICLR 2025 findings) |

## Variants

### Standard Transcoder

Maps MLP input to MLP output through sparse features:

```python
from mech_interp.transcoders import Transcoder, TranscoderConfig

cfg = TranscoderConfig(d_model=768, d_hidden=768*8, l1_coeff=1e-4)
tc = Transcoder(cfg)

# Forward pass
predicted_output, features, loss_dict = tc(mlp_input, mlp_output)
```

### Skip Transcoder

Adds a learnable affine skip connection to handle the "boring" linear part:

```python
from mech_interp.transcoders import SkipTranscoder

tc = SkipTranscoder(cfg)
# output = skip(mlp_input) + sparse_path(mlp_input)
```

### Cross-Layer Transcoder (CLT)

Features read from one layer's residual stream and contribute to multiple subsequent MLP outputs:

```python
from mech_interp.transcoders import CrossLayerTranscoder

cfg = TranscoderConfig(d_model=768, d_hidden=768*8, n_layers=6)
clt = CrossLayerTranscoder(cfg)

predictions, features, loss_dict = clt(residual_stream, mlp_outputs_dict)
```

CLTs enable **circuit tracing** - following information flow across multiple layers through shared sparse features.

## Training

```python
from mech_interp.transcoders import TranscoderTrainer

trainer = TranscoderTrainer(tc, cfg)
# Collect MLP input/output pairs
mlp_in, mlp_out = TranscoderTrainer.collect_mlp_pairs(model, tokens, layer=5)
```

## References

- Dunefsky et al., "Transcoders Beat Sparse Autoencoders for Interpretability" (ICLR 2025)
- Anthropic, "Circuit Tracing: Revealing Computational Graphs in Language Models" (March 2025)
