# Sparse Autoencoders (SAEs)

## Overview

Sparse Autoencoders are the primary tool for decomposing neural network activations into interpretable features. They address the **polysemanticity problem**: individual neurons in neural networks often respond to multiple, unrelated concepts, making them difficult to interpret.

SAEs solve this by learning an overcomplete dictionary of features where each feature ideally corresponds to a single interpretable concept (monosemanticity).

## The Polysemanticity Problem

Neural networks encode more features than they have neurons through **superposition** - representing features as non-orthogonal directions in activation space. This means a single neuron may activate for multiple unrelated concepts, and a single concept may be distributed across many neurons.

SAEs overcome this by projecting activations into a higher-dimensional space where individual dictionary elements can be monosemantic.

## Architecture

### Standard SAE (ReLU + L1)

```
Input:  x ∈ R^{d_model}
Encode: f = ReLU(W_enc @ (x - b_dec) + b_enc)     f ∈ R^{d_sae}
Decode: x̂ = W_dec @ f + b_dec                       x̂ ∈ R^{d_model}

Loss:   L = MSE(x, x̂) + λ * L1(f)
```

The L1 penalty on features `f` encourages sparsity - most features should be zero for any given input.

```python
from mech_interp.sae import StandardSAE, SAEConfig

cfg = SAEConfig(d_model=768, d_sae=768*8, l1_coeff=8e-5)
sae = StandardSAE(cfg)

# Encode and decode
features = sae.encode(activations)  # Sparse features
reconstructed = sae.decode(features)  # Reconstruction
x_hat, features, loss_dict = sae(activations)  # Full forward
```

### TopK SAE

Instead of an L1 penalty, TopK SAEs enforce sparsity structurally by keeping only the top-k feature activations:

```python
from mech_interp.sae import TopKSAE

cfg = SAEConfig(d_model=768, d_sae=768*8, k=50)
sae = TopKSAE(cfg)
features = sae.encode(activations)  # Exactly k non-zero features
```

### JumpReLU SAE

JumpReLU uses learnable per-feature thresholds: `f(x) = x * (x > θ)` where `θ` is learned:

```python
from mech_interp.sae import JumpReLUSAE

cfg = SAEConfig(d_model=768, d_sae=768*8, jumprelu_init_threshold=0.01)
sae = JumpReLUSAE(cfg)
```

## Training

```python
from mech_interp.sae import SAETrainer

trainer = SAETrainer(sae, cfg)
metrics = trainer.train(activation_iterator, n_steps=10000)
```

**Key hyperparameters:**
- `l1_coeff`: Controls sparsity vs reconstruction tradeoff (typical: 8e-5 for GPT-2)
- `d_sae`: Dictionary size (typical: 4x to 64x expansion)
- `lr`: Learning rate (typical: 4e-4)

**Key metrics:**
- **L0**: Average number of active features (target: ~50-200)
- **MSE**: Reconstruction error
- **Loss recovered**: Fraction of CE loss recovered vs zero ablation

## Feature Analysis

```python
from mech_interp.sae import FeatureAnalyzer

analyzer = FeatureAnalyzer(trained_sae)
stats = analyzer.compute_feature_stats(activations)
top_examples = analyzer.get_max_activating_examples(activations, feature_idx=42, k=10)
density = analyzer.compute_feature_density(activations)
dead_features = analyzer.find_dead_features(activations)
```

## References

- Bricken et al., "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning" (Anthropic, 2023)
- Templeton et al., "Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet" (Anthropic, 2024)
- Cunningham et al., "Sparse Autoencoders Find Highly Interpretable Features in Language Models" (2023)
- Gao et al., "Scaling and Evaluating Sparse Autoencoders" (2024)
- Rajamanoharan et al., "Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU SAEs" (2024)
