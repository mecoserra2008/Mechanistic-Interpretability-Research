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

## 8. Model Diffing (What Did Fine-Tuning Change?)

**Challenge**: Given a base model and its fine-tuned version, *which features were added, removed, or kept?* This matters for safety (understanding what RLHF actually did), debugging (did fine-tuning break a capability?), and science (what concepts are model-universal vs task-specific?).

**Status**: Standard SAE comparison across models is confounded by training-run variance - features that look "different" might just be permutations of the same concept. Crosscoders (Anthropic, Oct 2024) solve this by jointly training a single dictionary that must reconstruct both models with *shared* features.

**Module**: `mech_interp.sae.crosscoder`

**Open hypotheses**:
- Fine-tuning primarily adds new features rather than modifying existing ones
- The ratio of shared/site-specific features is a predictor of fine-tuning risk
- Safety features are often among the "added" features in chat-tuned models
- Model diffing generalizes to comparing across layers within a single model

**Key tools**:
- `Crosscoder`: Joint encoder + per-site decoders with total-norm normalization
- `CrosscoderTrainer`: L1 penalty weighted by total decoder norm across sites
- `analyze_model_diff`: Classifies features as shared / site-A-specific / site-B-specific

---

## 9. Feature-Level Circuit Tracing (Attribution Graphs)

**Challenge**: Component-level circuits (attention heads, MLPs) are hard to interpret because a single component implements many different things. Feature-level circuits use SAE/transcoder features as nodes, producing traces like "months-of-year → days-in-February → logit for '28'" that humans can actually read.

**Status**: Anthropic's March 2025 circuit tracing work demonstrated this on Claude 3.5 Haiku, producing interpretable traces for multi-step reasoning, planning, and multilingual behaviors. This is the current frontier of large-model interpretability.

**Module**: `mech_interp.circuit_discovery.attribution_graph`

**Open hypotheses**:
- Attribution graphs reveal genuine algorithmic structure (e.g., planning, lookup tables)
- Pruning by attribution threshold yields sparse, interpretable subgraphs
- The fraction of task behavior explained by the top-k attribution paths is a completeness metric
- Error nodes (unexplained residuals) decrease as SAE quality improves

**Key tools**:
- `AttributionGraphBuilder`: Extracts active features per (layer, position) and computes linearized attribution edges
- `AttributionGraph`: DAG with prune-by-score, top-k path finding, and conversion to component Circuit
- Support for mixing SAEs at multiple hook points into a unified feature basis

---

## 10. Behavior-Mediating Directions (Refusal Direction)

**Challenge**: Can complex, open-ended behaviors like refusal, sycophancy, or deception be mediated by a *single direction* in activation space? If yes, this direction can be found via difference-of-means on contrastive prompts and permanently ablated by weight surgery.

**Status**: Arditi et al. (NeurIPS 2024) demonstrated that refusal in chat-tuned models IS rank-1 mediated, and directional ablation bypasses refusal more completely than prompt-based jailbreaks. Open question: does this generalize to other behaviors and model families?

**Module**: `mech_interp.steering.refusal_direction`

**Open hypotheses**:
- Refusal is mediated by a single direction across diverse harmful requests (confirmed)
- Other behaviors (sycophancy, deception, honesty) are similarly low-rank
- The optimal direction lives at a specific mid-layer depth that scales with model size
- Weight-level directional ablation is more robust to context than activation-level steering

**Key tools**:
- `RefusalDirectionFinder`: Difference-of-means extraction + scoring by on-the-fly projection ablation
- `DirectionalAblator`: Permanent orthogonal projection applied to W_O, W_out, W_E, W_pos
- Reversible via `restore()` for comparison experiments

---

## 11. Feature-to-Feature Causal Circuits (SHIFT)

**Challenge**: Discovering circuits at the feature level (not component level), including *error nodes* that account for what the SAE couldn't explain. Enables SHIFT - surgical debiasing by ablating specific features that encode spurious correlations.

**Status**: Marks et al. (ICLR 2025) demonstrated feature circuits for linguistic tasks and used SHIFT to remove gender bias from a pronoun prediction task without retraining. Scaling to large models and diverse tasks is ongoing.

**Module**: `mech_interp.circuit_discovery.sparse_feature_circuits`

**Open hypotheses**:
- Feature circuits have predictable structure (feedforward, not recurrent through attention)
- Error nodes concentrate at specific layers where SAE quality is weakest
- SHIFT ablation of spurious features generalizes off-distribution better than retraining
- The fraction of task behavior captured by feature circuits predicts SAE interpretability

**Key tools**:
- `SparseFeatureCircuitFinder`: Integrated-gradient-style attribution between feature pairs
- `SparseFeatureCircuit`: Data structure with error nodes, feature nodes, and attribution scoring
- `SHIFTAblator`: Zero spurious features via encode-modify-decode during inference

---

## 12. Information-Theoretic Probing (MDL)

**Challenge**: Standard probing accuracy conflates "the representation encodes the property" with "the probe can memorize the labels". A high-capacity probe always achieves high accuracy, even on random labels. How do we distinguish genuine encoding from memorization?

**Status**: Voita & Titov (2020) proposed Minimum Description Length (MDL) probing, which measures the *codelength* needed to transmit labels given representations. Lower codelength = better encoding. This has gained traction but hasn't been integrated into mainstream interpretability frameworks.

**Module**: `mech_interp.probing.mdl_probe`

**Open hypotheses**:
- MDL compression ratio is a better predictor of feature quality than probe accuracy
- Prequential (online) MDL is robust to probe hyperparameters
- Variational MDL matches prequential MDL at a fraction of the compute
- Compression ratio correlates with feature interpretability scores

**Key tools**:
- `MDLProbe.online_code`: Prequential codelength on exponentially-growing prefixes
- `MDLProbe.variational_code`: Bayesian probe with KL-regularized posterior
- `MDLReport`: Compression ratio, per-block prequential losses, codelength reduction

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
