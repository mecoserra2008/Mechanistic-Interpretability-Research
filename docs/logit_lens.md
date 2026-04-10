# Logit Lens & Tuned Lens

## Overview

The **Logit Lens** projects intermediate residual stream activations through the model's final unembedding layer to observe how the model's predictions evolve across layers. The **Tuned Lens** improves on this by learning a per-layer affine transform that corrects for representational drift.

## Logit Lens

### Concept

At any intermediate layer, the residual stream contains the model's "current belief" about the output. By projecting this through the final LayerNorm and unembedding matrix, we can read out what the model would predict if it stopped processing at that layer.

```
prediction_at_layer_i = Unembed(LayerNorm(residual_stream[layer_i]))
```

### Usage

```python
from mech_interp.lens import LogitLens

ll = LogitLens(model)

# Get predictions at every layer
results = ll.run(model, tokens)  # dict: layer_idx -> (batch, seq, vocab) logits

# Get top-k token predictions at each layer
top_preds = ll.get_top_predictions(model, tokens, tokenizer, k=5)
```

### Limitations

The logit lens assumes the residual stream at every layer is in the same "format" as the final layer. In practice, intermediate representations undergo **representational drift** - they're encoded in layer-specific coordinate systems that the unembedding wasn't trained to decode.

## Tuned Lens

The Tuned Lens addresses representational drift by learning a per-layer affine transformation:

```
prediction_at_layer_i = Unembed(LayerNorm(W_lens[i] @ residual[i] + b_lens[i]))
```

### Usage

```python
from mech_interp.lens import TunedLens

tl = TunedLens(model)

# Train the lens parameters
tl.train_lens(model, token_dataset, epochs=5, lr=1e-3)

# Get tuned predictions
results = tl.run(model, tokens)
```

### Training

For each layer, the tuned lens minimizes KL divergence between the lens prediction and the model's final output distribution.

## References

- nostalgebraist, "Interpreting GPT: The Logit Lens" (2020)
- Belrose et al., "Eliciting Latent Predictions from Transformers with the Tuned Lens" (2023)
