# Mechanistic Interpretability: Field Overview

## Table of Contents

1. [What Is Mechanistic Interpretability?](#what-is-mechanistic-interpretability)
2. [Motivation: Why Mechanistic Interpretability Matters](#motivation-why-mechanistic-interpretability-matters)
3. [Key Research Groups](#key-research-groups)
4. [History of the Field](#history-of-the-field)
5. [Taxonomy of Techniques](#taxonomy-of-techniques)
6. [Relationship to AI Safety](#relationship-to-ai-safety)
7. [Framework Overview](#framework-overview)
8. [References](#references)

---

## What Is Mechanistic Interpretability?

Mechanistic interpretability (mech interp) is the subfield of machine learning research that
aims to **reverse-engineer the internal computations** of neural networks. Rather than treating
models as black boxes and studying only their input-output behavior, mechanistic interpretability
seeks to identify the concrete algorithms, representations, and circuits that a model uses to
produce its outputs.

The central thesis is that neural networks learn **interpretable algorithms** composed of
identifiable components -- attention heads, MLP neurons, directions in activation space -- that
can be understood individually and in combination. The goal is to turn a trained neural network
into a fully understood program: every parameter has a known purpose, every behavior has a
traceable cause.

This stands in contrast to several related but distinct approaches:

| Approach | Goal | Granularity |
|---|---|---|
| **Behavioral evaluation** | Test model capabilities on benchmarks | Input-output only |
| **Probing / representation analysis** | Test what information is encoded | Activations at a layer |
| **Attribution methods** (saliency maps) | Which inputs matter for an output | Input-output gradient |
| **Mechanistic interpretability** | How does the model compute its answer | Internal algorithms |

Mechanistic interpretability is distinguished by its commitment to **causal** and **mechanistic**
explanations. It is not enough to show that information is present in a representation; one must
show the computational mechanism by which that information is used.

---

## Motivation: Why Mechanistic Interpretability Matters

### The Alignment Problem

As language models are deployed in increasingly consequential domains, we need to verify that
they behave as intended. Mechanistic interpretability offers the prospect of **auditing models
from the inside**: checking not just that a model gives the right answer, but that it arrives
at the answer for the right reasons.

### Emergent Capabilities and Risks

Large language models exhibit emergent capabilities that were not explicitly trained. Understanding
the mechanisms behind emergence could help predict when dangerous capabilities (such as deception
or power-seeking) might appear.

### Scientific Understanding

Neural networks have become the most powerful function approximators available. Understanding
how they work is a basic scientific question with potential implications for neuroscience,
cognitive science, and the theory of computation.

### Debugging and Improvement

Mechanistic understanding enables targeted debugging. If we can identify the circuit responsible
for a failure mode, we can surgically intervene -- editing specific weights, fine-tuning
specific components, or ablating problematic pathways.

---

## Key Research Groups

### Anthropic -- Transformer Circuits Team

The Transformer Circuits team at Anthropic has been the most prolific contributor to the field.
Key contributions include:

- **"A Mathematical Framework for Transformer Circuits"** (Elhage et al., 2021): Established
  the foundational framework for analyzing attention heads via QK and OV circuits in
  two-layer attention-only transformers.
- **"Toy Models of Superposition"** (Elhage et al., 2022): Demonstrated that neural networks
  represent more features than they have dimensions, using superposition. This motivated the
  dictionary learning approach.
- **"Towards Monosemanticity"** (Bricken et al., 2023): Introduced sparse autoencoders (SAEs)
  as a tool for decomposing polysemantic neurons into interpretable features, applied to a
  one-layer transformer.
- **"Scaling Monosemanticity"** (Templeton et al., 2024): Scaled SAEs to Claude 3 Sonnet,
  finding interpretable features at production scale including safety-relevant features.
- **"Circuit Tracing"** (Anthropic, 2025): Introduced cross-layer transcoders (CLTs) and
  demonstrated end-to-end circuit tracing in large language models.

### EleutherAI

EleutherAI has contributed important open-source tools and research:

- **TransformerLens**: The standard open-source library for mechanistic interpretability,
  providing hooked transformer models with activation caching and intervention support.
- **Tuned Lens** (Belrose et al., 2023): Improved on the logit lens by learning per-layer
  affine transforms to correct for representational drift.
- **SAELens**: Open-source library for training and analyzing sparse autoencoders.

### Stanford NLP / Center for Research on Foundation Models (CRFM)

- Research on probing classifiers, causal abstraction, and interchange interventions.
- **Causal Abstractions** (Geiger et al., 2021): Formal framework for testing whether
  neural networks implement specific causal models.
- Contributions to understanding in-context learning, factual recall, and reasoning circuits.

### Redwood Research

- **Causal Scrubbing** (Chan et al., 2022): A rigorous framework for testing interpretability
  hypotheses by recursively verifying causal claims about model components.
- Research on adversarial robustness of interpretability claims.
- Contributions to deception detection and alignment-relevant interpretability.

### DeepMind

- **JumpReLU SAEs** (Rajamanoharan et al., 2024): Introduced learnable per-feature thresholds
  as an alternative to L1 sparsity penalties.
- Research on scaling sparse autoencoders and feature universality.

### Other Notable Contributors

- **Arthur Conmy** (DeepMind/independent): ACDC algorithm for automated circuit discovery.
- **Kevin Wang, Alexandre Variengien et al.**: "Interpretability in the Wild" -- the
  Indirect Object Identification circuit in GPT-2 small.
- **David Bau, Kevin Meng et al.** (Northeastern/MIT): ROME and causal tracing for
  localizing and editing factual knowledge.
- **nostalgebraist**: Introduced the logit lens concept.

---

## History of the Field

### Phase 1: Feature Visualization (2015--2020)

The field's roots lie in **feature visualization** for convolutional neural networks. Techniques
like activation maximization (Erhan et al., 2009), DeepDream (Mordvintsev et al., 2015), and
the Circuits work at OpenAI (Olah et al., 2020) demonstrated that individual neurons and
channels in vision models could be understood as feature detectors (edges, textures, object
parts).

The key insight from this era was that neural networks build hierarchical representations:
early layers detect simple features, later layers compose them into complex ones. The "Circuits"
thread at OpenAI showed that specific pathways through a network implement meaningful
computations (e.g., curve detectors built from edge detectors).

### Phase 2: Transformer Circuits (2021--2022)

With the rise of transformer-based language models, researchers adapted circuit-level analysis
to attention-based architectures:

- **Induction heads** (Olsson et al., 2022): A two-head motif ([A][B]...[A] -> [B]) that
  implements in-context copying and appears to be a universal mechanism across models.
- **IOI circuit** (Wang et al., 2022): A complete reverse-engineering of how GPT-2 small
  solves the Indirect Object Identification task, mapping 26 attention heads across 7
  classes to specific algorithmic roles.
- **Causal tracing** (Meng et al., 2022): Localizing factual knowledge storage to specific
  MLP layers in GPT-style models.

This phase established the methodology: define a task, identify the relevant components
using activation patching, characterize each component's role, and verify the circuit's
faithfulness and minimality.

### Phase 3: Dictionary Learning and Superposition (2022--2024)

The discovery that neurons are **polysemantic** -- a single neuron can respond to multiple
unrelated features -- posed a fundamental challenge. The "Toy Models of Superposition"
paper (Elhage et al., 2022) provided a theoretical framework: networks represent more features
than they have dimensions by encoding features as nearly-orthogonal directions in activation
space.

This motivated **dictionary learning** approaches:

- **Sparse Autoencoders** (Cunningham et al., 2023; Bricken et al., 2023): Train an
  overcomplete autoencoder with a sparsity penalty to decompose activations into
  interpretable, monosemantic features.
- **TopK SAEs** (Gao et al., 2024): Replace the L1 penalty with structural top-k sparsity
  for more controllable feature counts.
- **JumpReLU SAEs** (Rajamanoharan et al., 2024): Use learnable per-feature thresholds for
  a middle ground between L1 and TopK approaches.
- **Scaling Monosemanticity** (Templeton et al., 2024): Applied SAEs to Claude 3 Sonnet,
  finding millions of interpretable features including safety-relevant concepts.

### Phase 4: Transcoders and End-to-End Circuits (2025)

The most recent phase addresses the limitations of SAEs for circuit analysis:

- **Transcoders** (Dunefsky et al., ICLR 2025): Replace SAEs with input-to-output mappings
  that directly model MLP computation, producing features better suited for circuit tracing.
- **Cross-Layer Transcoders** (Anthropic, 2025): Extend transcoders across multiple layers
  to capture cross-layer computational patterns.
- **Circuit Tracing** (Anthropic, 2025): End-to-end methodology for tracing complete circuits
  through large language models using CLTs.

---

## Taxonomy of Techniques

### 1. Sparse Dictionary Learning

Decompose model activations into interpretable features using overcomplete dictionaries.

| Technique | Module | Purpose |
|---|---|---|
| **Standard SAE** (ReLU + L1) | `mech_interp.sae.StandardSAE` | Baseline feature extraction |
| **TopK SAE** | `mech_interp.sae.TopKSAE` | Structural sparsity, no L1 tuning |
| **JumpReLU SAE** | `mech_interp.sae.JumpReLUSAE` | Learnable per-feature thresholds |
| **Transcoder** | `mech_interp.transcoders.Transcoder` | MLP input->output feature mapping |
| **Skip Transcoder** | `mech_interp.transcoders.SkipTranscoder` | Transcoder with affine bypass |
| **Cross-Layer Transcoder** | `mech_interp.transcoders.CrossLayerTranscoder` | Multi-layer feature mapping |

### 2. Causal Intervention Methods

Determine which components are causally responsible for model behavior.

| Technique | Module | Purpose |
|---|---|---|
| **Activation patching** | `mech_interp.activation_patching.activation_patch` | Replace activations from clean run into corrupt run |
| **Path patching** | `mech_interp.activation_patching.path_patch` | Isolate effect of specific computational paths |
| **Causal tracing** | `mech_interp.activation_patching.causal_trace` | Localize knowledge storage by systematic restoration |
| **Resample ablation** | `mech_interp.activation_patching.resample_ablation` | Test component importance via resampled activations |
| **Mean / Zero ablation** | `mech_interp.activation_patching.mean_ablation` | Simpler ablation baselines |

### 3. Prediction Lenses

Project intermediate representations to vocabulary space.

| Technique | Module | Purpose |
|---|---|---|
| **Logit Lens** | `mech_interp.lens.LogitLens` | Direct projection through unembedding |
| **Tuned Lens** | `mech_interp.lens.TunedLens` | Learned per-layer affine correction |

### 4. Circuit Discovery

Find minimal computational subgraphs responsible for specific behaviors.

| Technique | Module | Purpose |
|---|---|---|
| **ACDC** | `mech_interp.circuit_discovery.ACDCCircuitFinder` | Automated edge pruning |
| **Edge attribution** | `mech_interp.circuit_discovery.EdgeAttribution` | Score edges by gradient or patching |
| **Minimality verification** | `mech_interp.circuit_discovery.verify_minimality` | Verify no redundant components |

### 5. Probing Classifiers

Test what information is linearly (or nonlinearly) accessible in representations.

| Technique | Module | Purpose |
|---|---|---|
| **Linear probe** | `mech_interp.probing.LinearProbe` | Test linear decodability |
| **Nonlinear probe** | `mech_interp.probing.NonlinearProbe` | Test nonlinear decodability |
| **Concept probe** | `mech_interp.probing.ConceptProbe` | Layer-by-layer concept analysis |

---

## Relationship to AI Safety

Mechanistic interpretability is widely regarded as one of the most promising technical
approaches to AI safety. The connections include:

### Deception Detection

If we can read off a model's internal representations, we might detect when a model's
internal "beliefs" diverge from its stated outputs -- a prerequisite for detecting deception
or sycophancy.

### Alignment Verification

Understanding the algorithms a model uses allows us to verify that it pursues the intended
objective rather than a proxy. For example, we could check whether a model optimizes for
user satisfaction (aligned) versus user engagement (misaligned).

### Scalable Oversight

As models become more capable than their human overseers in specific domains, mechanistic
interpretability could provide an independent verification channel -- checking the model's
reasoning process rather than just its conclusions.

### Targeted Interventions

When problems are identified, mechanistic understanding enables precise fixes: editing specific
features, ablating dangerous circuits, or steering behavior through activation engineering.

### Safety-Relevant Features

The "Scaling Monosemanticity" work (Templeton et al., 2024) found SAE features corresponding to
safety-relevant concepts: deception, manipulation, dangerous knowledge, and sycophancy. This
suggests that safety properties may be mechanistically tractable.

### Open Challenges

- **Scalability**: Current techniques work well on small to medium models but face challenges
  at the largest scales.
- **Completeness**: We can identify circuits for specific behaviors, but fully reverse-engineering
  all of a model's capabilities remains far out of reach.
- **Faithfulness**: Interpretability claims must be rigorously validated -- a plausible-sounding
  explanation is not necessarily the correct one.
- **Automation**: Manual circuit analysis does not scale. Automated methods (ACDC, attribution
  patching) are promising but still imperfect.

---

## Framework Overview

This framework (`mech_interp`) implements the core techniques described above in a unified
Python library built on PyTorch. The architecture follows a modular design:

```
mech_interp/
  models/            # HookedTransformer with activation caching and hooks
  sae/               # Sparse autoencoders: Standard, TopK, JumpReLU
  transcoders/       # Transcoders: Standard, Skip, Cross-Layer
  activation_patching/  # Patching, path patching, causal tracing, ablation
  lens/              # Logit Lens, Tuned Lens
  circuit_discovery/  # ACDC, edge attribution, minimality verification
  probing/           # Linear, nonlinear, and concept probes
  induction_heads/   # Induction head detection and scoring
  attention/         # Attention pattern analysis, QK/OV analysis
  superposition/     # Superposition toy models and geometry
  visualization/     # Plotting utilities
  utils/             # Shared utilities (metrics, caching, data)
```

### Quick Start

```python
from mech_interp.models import HookedTransformer
from mech_interp.sae import StandardSAE, SAEConfig, SAETrainer
from mech_interp.activation_patching import activation_patch
from mech_interp.lens import LogitLens
from mech_interp.circuit_discovery import ACDCCircuitFinder
from mech_interp.probing import LinearProbe

# Load a model
model = HookedTransformer.from_pretrained("gpt2")

# Train an SAE on MLP activations
cfg = SAEConfig(d_model=768, d_sae=768*8)
sae = StandardSAE(cfg)
trainer = SAETrainer(sae, cfg)

# Run the logit lens
lens = LogitLens(model)
predictions = lens.run(model, tokens)

# Find circuits with ACDC
finder = ACDCCircuitFinder(model, metric_fn=logit_diff, threshold=0.01)
circuit = finder.find_circuit(clean_tokens, corrupt_tokens)
```

---

## References

1. Olah, C., Mordvintsev, A., & Schubert, L. (2017). "Feature Visualization." *Distill*.
2. Olah, C., Cammarata, N., Schubert, L., Goh, G., Petrov, M., & Carter, S. (2020). "Zoom In: An Introduction to Circuits." *Distill*.
3. Elhage, N., Nanda, N., Olsson, C., et al. (2021). "A Mathematical Framework for Transformer Circuits." *Transformer Circuits Thread*, Anthropic.
4. Elhage, N., Hume, T., Olsson, C., et al. (2022). "Toy Models of Superposition." *Transformer Circuits Thread*, Anthropic.
5. Olsson, C., Elhage, N., Nanda, N., et al. (2022). "In-context Learning and Induction Heads." *Transformer Circuits Thread*, Anthropic.
6. Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2022). "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small." *ICLR 2023*.
7. Meng, K., Bau, D., Mitchell, A., & Belinkov, Y. (2022). "Locating and Editing Factual Associations in GPT." *NeurIPS 2022*.
8. Cunningham, H., Ewart, A., Riggs, L., Huben, R., & Sharkey, L. (2023). "Sparse Autoencoders Find Highly Interpretable Features in Language Models." *ICLR 2024*.
9. Bricken, T., Templeton, A., Batson, J., et al. (2023). "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning." *Transformer Circuits Thread*, Anthropic.
10. Conmy, A., Mavor-Parker, A., Lynch, A., Heimersheim, S., & Garriga-Alonso, A. (2023). "Towards Automated Circuit Discovery for Mechanistic Interpretability." *NeurIPS 2023*.
11. Belrose, N., Furman, Z., Smith, L., et al. (2023). "Eliciting Latent Predictions from Transformers with the Tuned Lens." *NeurIPS 2023*.
12. Templeton, A., Conerly, T., Marcus, J., et al. (2024). "Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet." *Transformer Circuits Thread*, Anthropic.
13. Gao, L., la Torre, T. D., Viber, H., Leong, T., Conerly, T., & Bloom, J. (2024). "Scaling and Evaluating Sparse Autoencoders." *arXiv preprint*.
14. Rajamanoharan, S., Conmy, A., Smith, L., et al. (2024). "Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders." *arXiv preprint*.
15. Dunefsky, J., Chlenski, P., & Nanda, N. (2025). "Transcoders Beat Sparse Autoencoders for Interpretability." *ICLR 2025*.
16. Anthropic. (2025). "Circuit Tracing: Revealing Computational Graphs in Language Models." *Anthropic Research*.
17. Geiger, A., Lu, H., Icard, T., & Potts, C. (2021). "Causal Abstractions of Neural Networks." *NeurIPS 2021*.
18. Chan, L., Garriga-Alonso, A., Goldowsky-Dill, N., et al. (2022). "Causal Scrubbing: A Method for Rigorously Testing Interpretability Hypotheses." *Alignment Forum*.
19. Hewitt, J., & Manning, C. D. (2019). "A Structural Probe for Finding Syntax in Word Representations." *NAACL 2019*.
20. Hewitt, J., & Liang, P. (2019). "Designing and Interpreting Probes with Control Tasks." *EMNLP 2019*.
21. Tigges, C., Hollinsworth, O., Geiger, A., & Nanda, N. (2023). "Linear Representations of Sentiment in Large Language Models." *arXiv preprint*.
22. nostalgebraist. (2020). "Interpreting GPT: The Logit Lens." *LessWrong*.
