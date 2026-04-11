"""Example 25: Function Vectors, Task Vectors, and Linear Representation Hypothesis.

Demonstrates three complementary tools for studying linear task
representations:
1. Function vectors (Todd et al. ICLR 2024): sum of top attention
   head outputs on few-shot prompts
2. Task vectors (Hendel et al. EMNLP 2023): cached residual stream
   at a specific layer
3. Linear Representation Hypothesis testing (Park et al.)
"""

import torch

from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.representations import (
    FunctionVectorExtractor,
    TaskVectorExtractor,
    LinearRepresentationTester,
)


def main() -> None:
    print("=" * 60)
    print("Function / Task Vectors & Linear Representation Hypothesis")
    print("=" * 60)

    cfg = TransformerConfig(
        d_model=48, n_layers=3, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    model = HookedTransformer(cfg)

    fewshot = torch.randint(0, 50, (4, 10))
    corrupted = torch.randint(50, 100, (4, 10))
    eval_tokens = torch.randint(0, 100, (2, 10))
    metric_fn = lambda logits: logits[:, -1, :10].sum()

    # ------------------------------------------------------------------
    # 1. Function vectors from attention heads
    # ------------------------------------------------------------------
    print("\n--- Function Vector Extraction ---")
    fve = FunctionVectorExtractor(model, top_k_heads=3)
    fv = fve.extract(fewshot, corrupted, metric_fn, task_name="toy")
    print(f"Contributing heads: {fv.contributing_heads}")
    print(f"Injection layer: {fv.injection_layer}")
    print(f"Vector norm: {fv.vector.norm().item():.4f}")

    # Inject function vector into zero-shot prompt
    zero_shot_logits = model(eval_tokens)
    injected_logits = fve.inject(eval_tokens, fv, coefficient=2.0)
    delta = (injected_logits - zero_shot_logits).norm().item()
    print(f"Output change after injection: {delta:.4f}")

    # ------------------------------------------------------------------
    # 2. Task vectors from residual stream
    # ------------------------------------------------------------------
    print("\n--- Task Vector Extraction ---")
    tve = TaskVectorExtractor(model, extraction_layer=1)
    tv = tve.extract(fewshot, task_name="toy")
    print(f"Extracted at layer {tv.layer}, position {tv.source_position}")
    print(f"Vector norm: {tv.vector.norm().item():.4f}")

    scores = tve.sweep_extraction_layer(fewshot, eval_tokens, metric_fn)
    print(f"\nPer-layer task vector metric scores:")
    for layer, score in sorted(scores.items()):
        print(f"  Layer {layer}: {score:.4f}")

    # ------------------------------------------------------------------
    # 3. Linear Representation Hypothesis testing
    # ------------------------------------------------------------------
    print("\n--- Linear Representation Hypothesis Testing ---")

    # Cache activations from positive/negative contrast prompts
    _, pos_cache = model.run_with_cache(fewshot)
    _, neg_cache = model.run_with_cache(corrupted)

    pos_acts = pos_cache["blocks.1.hook_resid_post"][:, -1, :]
    neg_acts = neg_cache["blocks.1.hook_resid_post"][:, -1, :]

    # Propose a direction (difference of means)
    direction = pos_acts.mean(dim=0) - neg_acts.mean(dim=0)

    tester = LinearRepresentationTester(subspace_random_trials=20)
    report = tester.test(direction, pos_acts, neg_acts)
    print(f"Subspace score:      {report.subspace_score:.4f}")
    print(f"Linearity score:     {report.linearity_score:.4f}")
    print(f"Ablation effect:     {report.causal_ablation_effect:.4f}")
    print(f"Addition effect:     {report.causal_addition_effect:.4f}")
    print(f"Passes LRH:          {report.passes_lrh}")

    # Concept arithmetic test
    a = pos_acts[0]
    b = neg_acts[0]
    c = pos_acts[1]
    d = a - b + c
    sim = tester.concept_arithmetic(a, b, c, d)
    print(f"Concept arithmetic (should be 1.0): {sim:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
