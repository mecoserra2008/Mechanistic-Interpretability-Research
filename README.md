# Mechanistic Interpretability Research Framework

A comprehensive Python framework implementing state-of-the-art techniques for **mechanistic interpretability** of neural networks. This framework provides tools for reverse-engineering how transformer models compute their outputs by identifying interpretable features, circuits, and computational mechanisms.

## Overview

Mechanistic interpretability aims to understand neural networks not as black boxes, but as computational systems whose internal mechanisms can be identified, analyzed, and verified. This framework implements the major techniques from the field, drawing from research by Anthropic, EleutherAI, Stanford NLP, and others.

### Implemented Techniques

| Module | Technique | Key References |
|--------|-----------|---------------|
| **`models`** | Hooked Transformers | [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) |
| **`sae`** | Sparse Autoencoders (Standard, TopK, JumpReLU) | [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) (2023) |
| **`transcoders`** | Transcoders (Standard, Skip, Cross-Layer) | [Transcoders Beat SAEs](https://arxiv.org/abs/2501.18823) (ICLR 2025) |
| **`activation_patching`** | Activation Patching, Path Patching, Causal Tracing | [Interpretability in the Wild](https://arxiv.org/abs/2211.00593) (2022) |
| **`lens`** | Logit Lens & Tuned Lens | [Eliciting Latent Predictions](https://arxiv.org/abs/2303.08112) (2023) |
| **`circuit_discovery`** | ACDC, Edge Attribution, Minimality | [Automated Circuit Discovery](https://arxiv.org/abs/2304.14997) (2023) |
| **`probing`** | Linear & Non-linear Probing Classifiers | [Hewitt & Manning](https://arxiv.org/abs/1906.02715) (2019) |
| **`induction_heads`** | Induction Head Detection & Analysis | [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads) (2022) |
| **`attention`** | QK/OV Circuit Analysis, Head Importance | [Mathematical Framework](https://transformer-circuits.pub/2021/framework) (2021) |
| **`superposition`** | Toy Models, Feature Geometry, Phase Transitions | [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model) (2022) |
| **`visualization`** | Attention, Feature, Circuit, Activation Plots | Inspired by [CircuitsVis](https://github.com/TransformerLensOrg/CircuitsVis) |
| **`universality`** | CKA, Mutual Nearest Neighbors, Feature Matching | [Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) (2024) |
| **`causal_scrubbing`** | Hypothesis Testing, Equivalence Classes | [Causal Scrubbing](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/) (Redwood, 2023) |
| **`auto_interp`** | Interpretability Scoring, Pattern Detection | [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity) (2024) |
| **`steering`** | Activation Steering, Feature Clamping, Refusal Direction | [Activation Addition](https://arxiv.org/abs/2308.10248) (2023), [Arditi et al.](https://arxiv.org/abs/2406.11717) (2024) |
| **`sae.crosscoder`** | Sparse Crosscoders for Model Diffing | [Sparse Crosscoders](https://transformer-circuits.pub/2024/crosscoders/) (Anthropic, 2024) |
| **`sae.gated_sae`** | Gated SAE with separate gate/magnitude paths | [Improving Dictionary Learning with Gated SAEs](https://arxiv.org/abs/2404.16014) (DeepMind, 2024) |
| **`sae.matryoshka_sae`** | Nested feature hierarchies | [Matryoshka SAEs](https://arxiv.org/abs/2503.17547) (Bussmann et al., 2024) |
| **`sae.end_to_end_sae`** | Downstream-KL-trained SAE | [End-to-End SAE](https://arxiv.org/abs/2405.12241) (Braun et al., 2024) |
| **`circuit_discovery.attribution_graph`** | Feature-Level Circuit Tracing | [Circuit Tracing / Attribution Graphs](https://transformer-circuits.pub/2025/attribution-graphs/) (Anthropic, 2025) |
| **`circuit_discovery.sparse_feature_circuits`** | Feature-to-Feature Circuits + SHIFT | [Sparse Feature Circuits](https://arxiv.org/abs/2403.19647) (Marks et al., ICLR 2025) |
| **`activation_patching.attribution_patching`** | Fast gradient-based patching (AtP*) | [Attribution Patching](https://arxiv.org/abs/2310.10348) (Syed, Nanda, Kramár, 2023) |
| **`probing.mdl_probe`** | MDL / Information-Theoretic Probing | [MDL Probing](https://arxiv.org/abs/2003.12298) (Voita & Titov, 2020) |
| **`probing.world_model_probe`** | World-state linear probes + causal intervention | [Othello-GPT](https://arxiv.org/abs/2210.13382) (Li et al., ICLR 2023) |
| **`representations`** | Function vectors, task vectors, LRH, LEACE/INLP | [Function Vectors](https://arxiv.org/abs/2310.15213), [LEACE](https://arxiv.org/abs/2306.03819) (2024) |
| **`attention.head_taxonomy`** | Automatic head classification | [Successor Heads](https://arxiv.org/abs/2312.09230) (Gould et al., ICLR 2024) |
| **`das`** | Distributed Alignment Search + Boundless DAS | [DAS](https://arxiv.org/abs/2303.02536), [Boundless DAS](https://arxiv.org/abs/2305.08809) (2023) |
| **`development`** | Grokking, LLC (SLT), feature formation | [Progress Measures for Grokking](https://arxiv.org/abs/2301.05217), [LLC](https://arxiv.org/abs/2308.12108) (2023) |
| **`safety`** | CCS, backdoor detection, sycophancy | [CCS](https://arxiv.org/abs/2212.03827), [Sleeper Agents](https://arxiv.org/abs/2401.05566) (2023-24) |
| **`benchmarks`** | IOI, SAE benchmark, circuit benchmark | [IOI](https://arxiv.org/abs/2211.00593), [SAEBench](https://www.neuronpedia.org/sae-bench) (2022-24) |
| **`auto_interp.dashboard`** | Feature dashboards for inspection | SAE-Vis, Neuronpedia (2023-24) |
| **`auto_interp.labeling`** | Automated template-based labeling | [Language Models Can Explain Neurons](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html) (OpenAI, 2023) |
| **`trading.architectures`** | KAN / Liquid NN / Neural SDE / Mamba / Regime-MoE / PINN | [KAN](https://arxiv.org/abs/2404.19756) (2024), [Liquid NNs](https://www.nature.com/articles/s42256-022-00556-7) (Nature MI 2022), [Mamba](https://arxiv.org/abs/2312.00752) (2024) |
| **`trading.robustness`** | Huber/Quantile/IQN losses, VIB, Concrete Dropout, CPC, Adv. | [Deep VIB](https://arxiv.org/abs/1612.00410), [IQN](https://arxiv.org/abs/1806.06923), [Concrete Dropout](https://arxiv.org/abs/1705.07832) |
| **`trading.uncertainty`** | Adaptive Conformal, Evidential Regression, Deep Ensembles | [ACI](https://arxiv.org/abs/2106.00170), [Evidential](https://arxiv.org/abs/1910.02600), [Deep Ensembles](https://arxiv.org/abs/1612.01474) |
| **`trading.causal`** | IRM, Neural Granger, causal feature selection | [IRM](https://arxiv.org/abs/1907.02893), [Neural Granger](https://arxiv.org/abs/1802.05842) |
| **`trading.backtesting`** | Purged K-Fold CV, Deflated Sharpe, Stationary Bootstrap | Lopez de Prado (2018), [Deflated SR](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551) |
| **`trading.analysis`** | Alpha decay, regime detection, policy distillation, PBO | [Soft Decision Trees](https://arxiv.org/abs/1711.09784), PBO (Bailey et al.) |
| **`world_models`** | DreamerV3 RSSM, MAML, Reptile, Structural Causal Models | [DreamerV3](https://arxiv.org/abs/2301.04104), [MAML](https://arxiv.org/abs/1703.03400), [CausRL](https://arxiv.org/abs/2102.11107) |

## Installation

```bash
# Clone the repository
git clone https://github.com/mecoserra2008/mechanistic-interpretability-research.git
cd mechanistic-interpretability-research

# Install in development mode
pip install -e ".[dev]"

# Or install dependencies directly
pip install -r requirements.txt
```

### Requirements

- Python 3.9+
- PyTorch >= 2.0.0
- einops, numpy, matplotlib, tqdm, jaxtyping, transformers, networkx

## Quick Start

### 1. Create a Hooked Transformer

```python
from mech_interp.models import HookedTransformer, TransformerConfig

# Create a small model
cfg = TransformerConfig(d_model=256, n_layers=4, n_heads=4, d_vocab=50257, n_ctx=512)
model = HookedTransformer(cfg)

# Or load a pretrained model
model = HookedTransformer.from_pretrained("gpt2")

# Cache all activations
tokens = torch.randint(0, 50257, (1, 32))
logits, cache = model.run_with_cache(tokens)
attention_patterns = cache["blocks.0.attn.hook_pattern"]
```

### 2. Train a Sparse Autoencoder

```python
from mech_interp.sae import StandardSAE, SAEConfig, SAETrainer

sae_cfg = SAEConfig(d_model=256, d_sae=256*8, l1_coeff=8e-5)
sae = StandardSAE(sae_cfg)
trainer = SAETrainer(sae, sae_cfg)

# Train on collected activations
metrics = trainer.train(activation_iterator, n_steps=10000)
```

### 3. Run Activation Patching

```python
from mech_interp.activation_patching import activation_patch

# Which components matter for this prediction?
patched_logits = activation_patch(
    model, clean_tokens, corrupt_tokens,
    hook_name="blocks.2.attn.hook_result",
    metric_fn=lambda logits: logits[0, -1, target_token]
)
```

### 4. Detect Induction Heads

```python
from mech_interp.induction_heads import detect_induction_heads, analyze_induction_circuit

# Find induction heads
heads = detect_induction_heads(model, threshold=0.4)
for layer, head, score in heads:
    print(f"L{layer}H{head}: induction_score={score:.3f}")

# Analyze the complete circuit
circuit = analyze_induction_circuit(model)
print(circuit.summary())
```

### 5. Analyze Superposition

```python
from mech_interp.superposition import ToyModelSuperposition

# Train a toy model with more features than dimensions
toy = ToyModelSuperposition(n_features=20, d_hidden=5, feature_probability=0.05)
losses = toy.train_model(n_steps=10000)
metrics = toy.analyze()
print(f"Features represented: {metrics.n_represented}/20")
```

## Project Structure

```
mech_interp/
├── models/              # Hooked transformer with full activation access
├── sae/                 # Sparse autoencoders (Standard, TopK, JumpReLU)
├── transcoders/         # Transcoders (Standard, Skip, Cross-Layer)
├── activation_patching/ # Causal intervention methods
├── lens/                # Logit Lens & Tuned Lens
├── circuit_discovery/   # ACDC, edge attribution, circuit verification
├── probing/             # Linear & non-linear probing classifiers
├── induction_heads/     # Induction head detection & circuit analysis
├── attention/           # QK/OV circuit analysis, head importance
├── superposition/       # Toy models, feature geometry, phase transitions
├── universality/        # Cross-model feature comparison (CKA, MNN)
├── causal_scrubbing/    # Rigorous circuit hypothesis testing
├── auto_interp/         # Automated interpretability scoring
├── steering/            # Feature steering & activation intervention
├── visualization/       # Plotting utilities
└── utils/               # Shared utilities (caching, metrics, data)

docs/                    # Detailed documentation for each technique
examples/                # 37 example scripts demonstrating each module
tests/                   # Comprehensive test suite (622 tests)
```

## Documentation

Detailed documentation for each technique is available in the `docs/` directory:

- [Field Overview](docs/overview.md) - Introduction to mechanistic interpretability
- [Sparse Autoencoders](docs/sparse_autoencoders.md) - SAE theory, variants, and training
- [Transcoders](docs/transcoders.md) - Transcoder architecture and comparison to SAEs
- [Activation Patching](docs/activation_patching.md) - Causal intervention methods
- [Logit Lens](docs/logit_lens.md) - Logit Lens and Tuned Lens
- [Circuit Discovery](docs/circuit_discovery.md) - Automated circuit finding
- [Probing](docs/probing.md) - Probing classifiers
- [Induction Heads](docs/induction_heads.md) - Induction head detection
- [Attention Analysis](docs/attention_analysis.md) - QK/OV circuit analysis
- [Superposition](docs/superposition.md) - Superposition and feature geometry
- [Feature Visualization](docs/feature_visualization.md) - Visualization techniques
- [API Reference](docs/api_reference.md) - Complete API documentation
- [Open Challenges](docs/open_challenges.md) - Open hypotheses and testing systems
- [Literature Review](docs/literature.md) - Comprehensive bibliography

## Running Tests

```bash
pytest tests/ -v
```

## Key References

1. **Elhage et al.** "A Mathematical Framework for Transformer Circuits" (2021)
2. **Olsson et al.** "In-context Learning and Induction Heads" (2022)
3. **Elhage et al.** "Toy Models of Superposition" (2022)
4. **Bricken et al.** "Towards Monosemanticity" (Anthropic, 2023)
5. **Conmy et al.** "Towards Automated Circuit Discovery for Mechanistic Interpretability" (2023)
6. **Templeton et al.** "Scaling Monosemanticity" (Anthropic, 2024)
7. **Dunefsky et al.** "Transcoders Beat Sparse Autoencoders for Interpretability" (ICLR 2025)
8. **Anthropic** "Circuit Tracing: Revealing Computational Graphs in Language Models" (2025)
9. **Huh et al.** "The Platonic Representation Hypothesis" (2024)
10. **Kornblith et al.** "Similarity of Neural Network Representations Revisited" (ICML 2019)
11. **Chan et al.** "Causal Scrubbing: A Method for Rigorously Testing Interpretability Hypotheses" (2023)
12. **Turner et al.** "Activation Addition: Steering Language Models Without Optimization" (2023)

## License

MIT License
