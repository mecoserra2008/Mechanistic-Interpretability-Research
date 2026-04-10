# API Reference

## mech_interp.models

### `TransformerConfig`
Dataclass for model configuration. Key fields: `d_model`, `n_layers`, `n_heads`, `d_head`, `d_mlp`, `d_vocab`, `n_ctx`, `act_fn`, `attn_only`.

### `HookPoint(name)`
Identity module with hook attachment. Methods: `add_hook(fn, direction)`, `remove_hooks()`, `has_hooks()`.

### `HookedTransformer(cfg)`
Transformer with hooks at every activation. Methods:
- `forward(tokens) -> logits`
- `run_with_cache(tokens, names_filter) -> (logits, cache)`
- `run_with_hooks(tokens, fwd_hooks, bwd_hooks) -> logits`
- `get_residual_stream(tokens, layer, include_mlp) -> Tensor`
- `from_pretrained(model_name, device) -> HookedTransformer`
- `hook_point_names() -> List[str]`
- `all_hook_points() -> Dict[str, HookPoint]`

### Components
- `Embed(cfg)` - Token embedding (W_E)
- `PosEmbed(cfg)` - Positional embedding (W_pos)
- `Unembed(cfg)` - Unembedding (W_U)
- `LayerNorm(cfg)` - Layer normalization
- `Attention(cfg, layer_idx)` - Multi-head attention with hooks on Q, K, V, pattern, result
- `MLP(cfg, layer_idx)` - Feed-forward with hooks on pre/post activations
- `TransformerBlock(cfg, layer_idx)` - Full block with hooks on resid_pre, resid_mid, resid_post

## mech_interp.sae

### `SAEConfig`
Fields: `d_model`, `d_sae`, `l1_coeff`, `lr`, `k`, `jumprelu_init_threshold`, `normalize_decoder`.

### `StandardSAE(cfg)`, `TopKSAE(cfg)`, `JumpReLUSAE(cfg)`
Methods: `encode(x) -> features`, `decode(features) -> x_hat`, `forward(x) -> (x_hat, features, loss_dict)`.

### `SAETrainer(sae, cfg)`
Methods: `train(activation_source, n_steps) -> metrics`, `train_step(activations) -> metrics`.

### `FeatureAnalyzer(sae)`
Methods: `get_max_activating_examples(acts, feature_idx, k)`, `compute_feature_stats(acts)`, `compute_feature_density(acts)`, `compute_feature_correlation(acts)`, `find_dead_features(acts)`.

## mech_interp.transcoders

### `TranscoderConfig`
Fields: `d_model`, `d_hidden`, `l1_coeff`, `lr`, `skip_connection`, `n_layers`.

### `Transcoder(cfg)`, `SkipTranscoder(cfg)`, `CrossLayerTranscoder(cfg)`
### `TranscoderTrainer(tc, cfg)`

## mech_interp.activation_patching

- `activation_patch(model, clean, corrupt, hook_name, metric_fn)` - Core activation patching
- `get_activation_patch_results(model, clean, corrupt, hook_names, metric_fn)` - Batch patching
- `path_patch(model, clean, corrupt, sender, receiver, metric_fn)` - Path patching
- `node_path_patch(model, clean, corrupt, nodes, metric_fn)` - Node-level path patching
- `edge_path_patch(model, clean, corrupt, edges, metric_fn)` - Edge-level path patching
- `causal_trace(model, tokens, corrupt_fn, hook_names, metric_fn)` - Causal tracing
- `resample_ablation(model, tokens, hook_name, metric_fn, n_samples)` - Resample ablation
- `mean_ablation(model, tokens, hook_name, mean_act, metric_fn)` - Mean ablation
- `zero_ablation(model, tokens, hook_name, metric_fn)` - Zero ablation

## mech_interp.lens

### `LogitLens(model)`
Methods: `run(model, tokens) -> Dict[int, Tensor]`, `get_top_predictions(model, tokens, tokenizer, k)`.

### `TunedLens(model)`
Methods: `train_lens(model, dataset, epochs, lr)`, `run(model, tokens) -> Dict[int, Tensor]`, `forward(resid, layer_idx)`.

## mech_interp.circuit_discovery

### `ACDCCircuitFinder(model, metric_fn, threshold)`
Methods: `find_circuit(clean, corrupt) -> Circuit`.

### `Circuit`
Dataclass with `nodes`, `edges`, `node_scores`, `edge_scores`. Methods: `add_node()`, `add_edge()`, `remove_edge()`, `get_downstream()`, `get_upstream()`, `to_networkx()`, `verify_faithfulness()`.

### `EdgeAttribution`
Methods: `score_edges_gradient()`, `score_edges_patching()`.

### `verify_minimality(circuit, model, tokens, metric_fn)`

## mech_interp.probing

### `LinearProbe(d_model, n_classes)`
Methods: `train_probe(acts, labels)`, `evaluate(acts, labels)`, `get_probe_direction(class_idx)`.

### `NonlinearProbe(d_model, hidden_dim, n_classes)`
### `ConceptProbe(model, concept_fn, concept_name, n_classes)`
Methods: `probe_layer(tokens, positions, layer)`, `probe_all_layers(tokens, positions)`.

## mech_interp.induction_heads

- `detect_induction_heads(model, seq_len, n_samples, threshold)` -> List[(layer, head, score)]
- `detect_previous_token_heads(model, ...)` -> List[(layer, head, score)]
- `compute_induction_score(attention_pattern, half_seq_len)` -> float
- `compute_prefix_matching_score(pattern, half_seq_len)` -> float
- `compute_copying_score(model, tokens, layer, head)` -> float
- `analyze_induction_circuit(model)` -> InductionCircuit

## mech_interp.attention

- `extract_attention_patterns(model, tokens, layers)` -> Dict[(layer,head), Tensor]
- `get_attention_pattern(model, tokens, layer, head)` -> Tensor
- `score_head_importance(model, tokens, metric_fn)` -> Dict[(layer,head), float]
- `ablate_head(model, tokens, layer, head, metric_fn)` -> float
- `analyze_qk_circuit(model, layer, head)` -> QKAnalysis
- `analyze_ov_circuit(model, layer, head)` -> OVAnalysis
- `compute_full_ov_circuit(model, layer, head)` -> Tensor (d_vocab, d_vocab)

## mech_interp.superposition

### `ToyModelSuperposition(n_features, d_hidden, feature_probability)`
Methods: `forward(x)`, `compute_loss(x)`, `train_model(n_steps)`, `analyze() -> SuperpositionMetrics`.

### `FeatureGeometry`
Static methods: `compute_dimensionality(W)`, `compute_interference(W)`, `compute_feature_benefit(W, importance, sparsity)`, `analyze(W)`.

### `InterferenceMeasurer`
Static methods: `measure_pairwise(W)`, `compute_superposition_score(W)`, `find_interfering_pairs(W)`, `measure_neuron_polysemanticity(W)`.

## mech_interp.visualization

- `plot_attention_pattern(pattern, tokens, title, save_path)` -> Figure
- `plot_attention_heads(patterns, n_cols, save_path)` -> Figure
- `plot_feature_dashboard(activations, feature_idx, save_path)` -> Figure
- `plot_feature_density(firing_rates, save_path)` -> Figure
- `plot_circuit(nodes, edges, node_scores, edge_scores, save_path)` -> Figure
- `plot_computation_graph(model_cfg, highlighted_nodes, save_path)` -> Figure
- `plot_activation_distribution(activations, title, save_path)` -> Figure
- `plot_layer_activations(cache, metric, save_path)` -> Figure

## mech_interp.utils

- `get_device(device)` -> torch.device
- `to_device(tensor, device)` -> Tensor
- `ActivationCache()` - Dict-like cache with `filter()`, `apply_to_all()`, `stack_activations()`, `accumulated_residual()`
- `cross_entropy_loss(logits, targets)`, `kl_divergence(p, q)`, `l0_norm(tensor)`, `l1_norm(tensor)`, `cosine_similarity(a, b)`, `explained_variance(original, reconstructed)`, `loss_recovered(orig, recon, zero)`
- `tokenize(text, tokenizer)`, `make_repeated_sequence(vocab_size, seq_len)`, `batch_iterator(data, batch_size)`, `generate_synthetic_features(n_features, d_hidden, n_samples)`
