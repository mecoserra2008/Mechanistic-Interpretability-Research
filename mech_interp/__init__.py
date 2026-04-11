"""
Mechanistic Interpretability Research Framework
================================================

A comprehensive Python framework implementing state-of-the-art techniques
for mechanistic interpretability of neural networks.

Modules:
    models              - Hooked transformer models with activation access
    sae                 - SAEs (Standard, TopK, JumpReLU) + Crosscoders
    transcoders         - Transcoders (Standard, Skip, Cross-Layer)
    activation_patching - Causal intervention methods
    lens                - Logit Lens and Tuned Lens
    circuit_discovery   - ACDC, completeness, attribution graphs,
                          sparse feature circuits (+ SHIFT)
    probing             - Linear, nonlinear, concept, and MDL probing
    induction_heads     - Induction head detection and analysis
    attention           - Attention pattern analysis
    superposition       - Superposition, feature geometry, phase transitions
    visualization       - Plotting and visualization utilities
    utils               - Shared utilities (metrics, caching, data)
    universality        - Cross-model feature comparison (CKA, MNN)
    causal_scrubbing    - Rigorous circuit hypothesis testing
    auto_interp         - Automated interpretability scoring
    steering            - Activation steering, feature clamping,
                          refusal direction extraction + ablation
"""

__version__ = "0.3.0"
