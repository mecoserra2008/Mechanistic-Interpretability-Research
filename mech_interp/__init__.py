"""
Mechanistic Interpretability Research Framework
================================================

A comprehensive Python framework implementing state-of-the-art techniques
for mechanistic interpretability of neural networks.

Modules:
    models              - Hooked transformer models with activation access
    sae                 - Sparse autoencoders (Standard, TopK, JumpReLU)
    transcoders         - Transcoders (Standard, Skip, Cross-Layer)
    activation_patching - Causal intervention methods
    lens                - Logit Lens and Tuned Lens
    circuit_discovery   - Automated circuit finding (ACDC) + completeness
    probing             - Linear and nonlinear probing classifiers
    induction_heads     - Induction head detection and analysis
    attention           - Attention pattern analysis
    superposition       - Superposition, feature geometry, phase transitions
    visualization       - Plotting and visualization utilities
    utils               - Shared utilities (metrics, caching, data)
    universality        - Cross-model feature comparison (CKA, MNN)
    causal_scrubbing    - Rigorous circuit hypothesis testing
    auto_interp         - Automated interpretability scoring
    steering            - Feature steering and activation intervention
"""

__version__ = "0.2.0"
