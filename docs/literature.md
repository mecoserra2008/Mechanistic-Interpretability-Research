# Literature Review: Mechanistic Interpretability

A comprehensive bibliography of key papers in mechanistic interpretability, organized by topic and chronologically within each section.

---

## Foundational Circuits Work

1. **Olah et al.** "Zoom In: An Introduction to Circuits" (2020). Distill. Introduced the circuits framework for understanding neural networks as compositions of interpretable features and circuits.

2. **Elhage et al.** "A Mathematical Framework for Transformer Circuits" (2021). Anthropic. Formalized the analysis of transformer circuits through QK and OV decompositions, establishing the mathematical basis for mechanistic interpretability of attention heads. https://transformer-circuits.pub/2021/framework

3. **Olsson et al.** "In-context Learning and Induction Heads" (2022). Anthropic. Discovered induction heads - attention heads implementing a match-and-copy algorithm - as a key mechanism for in-context learning. Showed they form through a phase transition during training. https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads

## Superposition & Polysemanticity

4. **Elhage et al.** "Toy Models of Superposition" (2022). Anthropic. Demonstrated that superposition (encoding more features than dimensions) arises naturally when features are sparse. Established the theoretical foundation for why neurons are polysemantic. https://transformer-circuits.pub/2022/toy_model

5. **Elhage et al.** "Softmax Linear Units" (2022). Anthropic. Proposed the SoLU activation function `x * softmax(x)` designed to reduce polysemanticity and encourage monosemantic neurons. https://transformer-circuits.pub/2022/solu

## Sparse Autoencoders & Dictionary Learning

6. **Bricken et al.** "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning" (2023). Anthropic. Landmark paper applying sparse autoencoders to decompose a 512-neuron layer into 4000+ interpretable features. Demonstrated that 70% of extracted features are interpretable. https://transformer-circuits.pub/2023/monosemantic-features

7. **Cunningham et al.** "Sparse Autoencoders Find Highly Interpretable Features in Language Models" (2023). ArXiv. Independent confirmation that SAEs extract interpretable features, with systematic evaluation methodology.

8. **Templeton et al.** "Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet" (2024). Anthropic. Extended SAEs to production-scale models (Claude 3 Sonnet), extracting tens of millions of interpretable features including safety-relevant ones. https://transformer-circuits.pub/2024/scaling-monosemanticity

9. **Gao et al.** "Scaling and Evaluating Sparse Autoencoders" (2024). OpenAI. Introduced TopK and BatchTopK SAE architectures that structurally enforce sparsity without L1 tuning.

10. **Rajamanoharan et al.** "Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders" (2024). DeepMind. Introduced JumpReLU activation with learnable per-feature thresholds.

## Transcoders & Cross-Layer Analysis

11. **Anthropic.** "Sparse Crosscoders: Connecting Concepts Across Layers" (2024). Introduced crosscoders for analyzing cross-layer features. https://transformer-circuits.pub/2024/crosscoders

12. **Dunefsky et al.** "Transcoders Beat Sparse Autoencoders for Interpretability" (2025). ICLR 2025. Showed transcoders produce more interpretable features than SAEs with direct feature-to-feature attribution.

13. **Anthropic.** "Circuit Tracing: Revealing Computational Graphs in Language Models" (2025). Introduced cross-layer transcoders (CLTs) and attribution graphs. Revealed backward planning in poetry generation and internal diagnoses in medical reasoning. https://transformer-circuits.pub/2025/attribution-graphs

## Causal Methods & Activation Patching

14. **Vig et al.** "Causal Mediation Analysis for Interpreting Neural NLP" (2020). Applied causal mediation analysis to understand how information flows through neural NLP models.

15. **Geiger et al.** "Causal Abstractions of Neural Networks" (2021). Stanford. Unified framework for causal interventions on neural networks, formalizing activation patching and related techniques.

16. **Meng et al.** "Locating and Editing Factual Associations in GPT" (2022). MIT. Used causal tracing to identify where factual knowledge is stored in GPT models, then edited those locations to update facts.

17. **Wang et al.** "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small" (2022). Discovered and verified a complete circuit for indirect object identification, pioneering path patching methodology.

## Logit Lens & Representation Analysis

18. **nostalgebraist.** "Interpreting GPT: The Logit Lens" (2020). Introduced projecting intermediate residual stream activations through the unembedding to observe prediction evolution.

19. **Belrose et al.** "Eliciting Latent Predictions from Transformers with the Tuned Lens" (2023). ArXiv:2303.08112. Improved on logit lens with learnable per-layer affine transforms correcting for representational drift.

## Probing

20. **Hewitt & Manning.** "A Structural Probe for Finding Syntax in Word Representations" (2019). ACL. Introduced structural probing for syntax trees in neural representations.

21. **Hewitt & Liang.** "Designing and Interpreting Probes with Control Tasks" (2019). EMNLP. Established methodology for probing with control tasks to ensure probes measure representation quality not probe complexity.

22. **Tigges et al.** "Linear Representations of Sentiment in Large Language Models" (2023). Demonstrated linear representation of sentiment direction in LLM activations.

23. **Gurnee & Tegmark.** "Language Models Represent Space and Time" (2024). Found linear representations of geographic and temporal information in language model activations.

## Automated Circuit Discovery

24. **Conmy et al.** "Towards Automated Circuit Discovery for Mechanistic Interpretability" (2023). ArXiv:2304.14997. Introduced the ACDC algorithm for automatically finding circuits in neural networks.

25. **"Formal Mechanistic Interpretability: Automated Circuit Discovery with Provable Guarantees"** (2026). Applied neural network verification techniques to provide mathematical guarantees on discovered circuits.

## Benchmarks & Evaluation

26. **"MIB: A Mechanistic Interpretability Benchmark"** (2025). ICML 2025. Established standardized evaluation for MI methods across models and tasks with public leaderboards.

## Intervention Libraries

27. **Wu et al.** "pyvene: A Library for Understanding and Improving PyTorch Models via Interventions" (2024). NAACL Demo. Stanford NLP library providing a unified framework for model interventions.

28. **Michel et al.** "Are Sixteen Heads Really Better than One?" (2019). NeurIPS. Showed most attention heads can be pruned without performance loss, establishing head importance scoring via ablation.

## Additional Important Work

29. **Nanda, N.** "TransformerLens" (2022). The foundational open-source library for mechanistic interpretability, providing hooked transformer models for activation access. https://github.com/TransformerLensOrg/TransformerLens

30. **Bloom et al.** "SAELens" (2024). Training and analyzing sparse autoencoders with support for multiple architectures. https://github.com/decoderesearch/SAELens

---

## Open Problems

- **Scaling**: Making interpretability techniques work on frontier models
- **Automation**: Reliable automated circuit discovery at scale
- **Completeness**: Verifying that discovered circuits capture all relevant computation
- **Multimodal**: Extending techniques to vision, audio, and multimodal models
- **Real-time**: Interpretability during training and inference
- **Verification**: Mathematical guarantees on interpretability claims
