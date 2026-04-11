"""
Mechanistic Interpretability Research Framework
================================================

A comprehensive Python framework implementing state-of-the-art techniques
for mechanistic interpretability of neural networks.

Modules:
    models              - Hooked transformer models with activation access
    sae                 - SAEs (Standard, TopK, JumpReLU, Gated, Matryoshka,
                          End-to-End) + Crosscoders
    transcoders         - Transcoders (Standard, Skip, Cross-Layer)
    activation_patching - Activation, path, causal tracing + AtP* attribution
    lens                - Logit Lens and Tuned Lens
    circuit_discovery   - ACDC, completeness, attribution graphs,
                          sparse feature circuits (+ SHIFT)
    probing             - Linear, nonlinear, concept, MDL, world model probes
    induction_heads     - Induction head detection and analysis
    attention           - Attention patterns + head taxonomy (copy, induction,
                          successor, previous-token, attention-sink, etc.)
    superposition       - Superposition, feature geometry, phase transitions
    visualization       - Plotting and visualization utilities
    utils               - Shared utilities (metrics, caching, data)
    universality        - Cross-model feature comparison (CKA, MNN)
    causal_scrubbing    - Rigorous circuit hypothesis testing
    auto_interp         - Interpretability scoring, dashboards, auto-labeling
    steering            - Activation steering, feature clamping, refusal
                          direction extraction + ablation
    representations     - Function vectors, task vectors, linear representation
                          hypothesis, LEACE/INLP/rank-1 concept erasure
    das                 - Distributed Alignment Search, Boundless DAS,
                          causal abstraction verification
    development         - Grokking analysis, LLC (singular learning theory),
                          feature formation tracking
    safety              - CCS (Contrast-Consistent Search), backdoor
                          detection, sycophancy direction
    benchmarks          - IOI benchmark, SAE benchmark, circuit benchmark
    trading             - Algorithmic trading: KAN, Liquid NN, Neural SDE,
                          SSM, MoE, robust losses, conformal prediction,
                          evidential regression, IRM, neural Granger,
                          backtesting, alpha decay, deflated Sharpe
    world_models        - Low-training world models: DreamerV3-style RSSM,
                          MAML/Reptile meta-learning, structural priors,
                          structural causal models with interventions
"""

__version__ = "0.5.0"
