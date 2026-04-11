# Open Challenges in Mechanistic Interpretability

This document maps the major open challenges in mechanistic interpretability as of 2025-2026 and describes the hypothesis-testing systems implemented in this framework to address them.

## 1. Feature Universality

**Challenge**: Do independently trained models learn the same internal features? If features are properties of the data distribution rather than artifacts of training, then interpretability findings should transfer across models.

**Status**: Partial evidence. The Platonic Representation Hypothesis (Huh et al., 2024) argues for convergence at scale. Early SAE comparisons show ~30-50% mutual nearest neighbor matching across seeds, but this varies by layer and feature type.

**Module**: `mech_interp.universality`

**Open hypotheses**:
- CKA scores increase with model scale (convergent representations)
- Correspondence is stronger at early layers (basic features) vs late layers (task-specific)
- Universal features have higher interpretability scores and lower polysemanticity
- The fraction of MNN pairs follows a power law with model size

**Key tools**:
- `CKA`: Centered Kernel Alignment for comparing representation structure
- `MutualNearestNeighbors`: Identifies feature pairs that are each other's closest match across models
- `FeatureMatcher`: Comprehensive comparison combining CKA, MNN, and activation correlations

---

## 2. Circuit Hypothesis Validation (Causal Scrubbing)

**Challenge**: Most circuits discovered by ACDC and related methods have NOT been rigorously validated. Standard activation patching only tests component *importance*, not the compositional *structure* of the computation.

**Status**: Redwood Research's causal scrubbing framework provides a principled methodology, but few published circuits pass it. This suggests either the circuits are incomplete or the computational structure is more complex than assumed.

**Module**: `mech_interp.causal_scrubbing`

**Open hypotheses**:
- Circuits discovered by ACDC systematically fail causal scrubbing validation
- Adding more nodes to a hypothesis monotonically improves loss recovered
- The gap between structured and random scrubbing predicts circuit quality
- Equivalence class definitions matter more than circuit topology

**Key tools**:
- `ComputationGraph`: Specify hypotheses about how the model computes a behavior
- `CausalScrubber`: Test hypotheses by resampling according to equivalence classes
- Per-node importance analysis via leave-one-out scrubbing

---

## 3. SAE Feature Absorption & Splitting

**Challenge**: Trained SAEs suffer from two pathologies that compromise interpretability:
- **Absorption**: One feature gradually subsumes another's function, creating features that look monosemantic but carry hidden information
- **Splitting**: A single concept fractures across many features, requiring constellation tracking

**Status**: Identified as major limitations by Anthropic's Scaling Monosemanticity work. No consensus on how to measure or prevent these phenomena.

**Module**: `mech_interp.sae.absorption`

**Open hypotheses**:
- Absorption rate increases with dictionary size (d_sae)
- JumpReLU SAEs have lower absorption rates than standard SAEs (learnable thresholds)
- Absorbed features tend to be more polysemantic before absorption
- Split clusters have correlated activation patterns and higher joint firing rates
- Absorption is more common at later layers where features are more complex

**Key tools**:
- `AbsorptionDetector`: Identifies absorption candidates (similar weights + asymmetric firing rates) and split clusters (similar weights + correlated activations)
- Quantitative metrics: absorption score, reconstruction improvement for clusters

---

## 4. Superposition Phase Transitions

**Challenge**: Superposition (representing more features than dimensions) undergoes discrete phase transitions as model capacity and feature sparsity vary. Understanding these transitions is critical because they determine when interpretability tools will succeed or fail.

**Status**: Elhage et al. (2022) demonstrated phase transitions in toy models, identifying antipodal, digon, and triangle arrangements. The critical sparsity thresholds for real models are unknown.

**Module**: `mech_interp.superposition.phase_transitions`

**Open hypotheses**:
- Phase transitions are sharp (first-order) for high-importance features and smooth (second-order) for low-importance features
- The critical sparsity follows a power law in the capacity ratio (n_features / d_hidden)
- Adding features doesn't linearly increase interference -- there are discrete capacity thresholds
- Phase boundaries shift with model architecture (attention-only vs full transformer)

**Key tools**:
- `PhaseTransitionMapper`: Systematically trains toy models across sparsity x capacity grids
- `PhaseDiagram`: Identifies phase boundaries and transition types (first-order vs second-order)
- Critical sparsity estimation per capacity ratio

---

## 5. Automated Interpretability

**Challenge**: Evaluating whether SAE features are interpretable currently requires expensive human annotation. Can we develop automated metrics that reliably predict human interpretability ratings?

**Status**: Bills et al. (2023) and Anthropic's work show promise with LLM-based evaluation, but purely computational metrics (no LLM in the loop) are less explored.

**Module**: `mech_interp.auto_interp`

**Open hypotheses**:
- Automated scores correlate with human interpretability ratings at r > 0.7
- The distribution of pattern types changes with layer depth (positional -> compositional)
- Monosemantic features cluster in specific score ranges across all metrics
- Features with high composite scores are better for downstream tasks (steering, probing)

**Key tools**:
- `InterpretabilityScorer`: Battery of automated metrics (sharpness, specificity, consistency, reconstruction, polysemanticity)
- `PatternDetector`: Classifies features by structural activation patterns (positional, frequency, contextual, compositional, inhibitory)

---

## 6. Circuit Completeness

**Challenge**: Circuit discovery methods focus on finding *minimal* circuits, but minimality is necessary but not sufficient for understanding. A minimal circuit may miss "helper" components, redundant pathways, or edge-case handling.

**Status**: No standard methodology exists for testing circuit completeness (as opposed to faithfulness/minimality). This is a gap between what circuit discovery finds and what full mechanistic understanding requires.

**Module**: `mech_interp.circuit_discovery.completeness`

**Open hypotheses**:
- Minimal circuits found by ACDC systematically miss "helper" components that improve robustness
- The residual (non-circuit) computation carries significant task-relevant information even at high faithfulness
- Circuit completeness increases with the strictness of the faithfulness threshold during discovery
- Real circuits have redundant pathways that any single minimal circuit will miss

**Key tools**:
- `CompletenessVerifier`: Tests residual information, knockout degradation, redundancy, missing components, and complementary faithfulness
- Composite completeness score combining multiple metrics

---

## 7. Feature Steering & Control

**Challenge**: Can discovered features be used for targeted model behavior modification? If interpretability findings enable precise control, this validates the representations AND provides a path to safer AI systems.

**Status**: Activation Addition (Turner et al., 2023) and Anthropic's feature steering experiments show promise but precision is limited. SAE-based steering should be more targeted than raw activation addition.

**Module**: `mech_interp.steering`

**Open hypotheses**:
- SAE-based steering produces fewer unintended side effects than raw activation addition
- Middle layers are most effective for semantic steering; early layers for syntactic
- Circuit-guided steering (intervening at bottlenecks) requires smaller perturbations
- Steering effects are compositional: multiple features combine predictably
- The optimal steering coefficient is predictable from feature statistics

**Key tools**:
- `ActivationSteerer`: Add/subtract SAE feature directions from the residual stream
- `FeatureClamper`: Force features to specific activation levels via encode-modify-decode
- Compositionality testing, optimal coefficient search, side effect measurement

---

## Experimental Protocol

For each hypothesis, the framework supports a standard experimental protocol:

1. **Setup**: Create model(s) and relevant SAE/circuit infrastructure
2. **Baseline**: Measure the hypothesis-relevant metrics without intervention
3. **Intervention**: Apply the specific test (scrubbing, steering, matching, etc.)
4. **Comparison**: Compare intervention results to baseline and random controls
5. **Statistical validation**: Repeat across seeds/models for significance

See the `examples/` directory (scripts 11-17) for complete worked examples of each system.

## References

- Bills et al., "Language Models Can Explain Neurons in Language Models" (OpenAI, 2023)
- Chan et al., "Causal Scrubbing" (Redwood Research, 2023)
- Conmy et al., "Towards Automated Circuit Discovery" (2023)
- Elhage et al., "Toy Models of Superposition" (2022)
- Huh et al., "The Platonic Representation Hypothesis" (2024)
- Kornblith et al., "Similarity of Neural Network Representations Revisited" (ICML 2019)
- Templeton et al., "Scaling Monosemanticity" (Anthropic, 2024)
- Turner et al., "Activation Addition" (2023)
- Zou et al., "Representation Engineering" (2023)
