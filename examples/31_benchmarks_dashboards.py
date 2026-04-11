"""Example 31: Benchmarks + feature dashboards + auto-labeling.

Demonstrates:
1. IOI benchmark evaluation
2. SAE benchmark (reconstruction, sparsity, loss recovery, etc.)
3. Circuit benchmark running a naive discovery method
4. Feature dashboard construction
5. Automated feature labeling
"""

import torch

from mech_interp.benchmarks import (
    IOIBenchmark, SAEBenchmark, CircuitBenchmark,
)
from mech_interp.circuit_discovery.subgraph import Circuit
from mech_interp.auto_interp import (
    FeatureDashboardBuilder, AutomatedLabeler,
)
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.sae import SAEConfig, StandardSAE


def main() -> None:
    print("=" * 60)
    print("Benchmarks, Dashboards & Auto-Labeling")
    print("=" * 60)

    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    model = HookedTransformer(cfg)
    sae = StandardSAE(SAEConfig(d_model=32, d_sae=64, device="cpu"))

    # ------------------------------------------------------------------
    # 1. IOI benchmark
    # ------------------------------------------------------------------
    print("\n--- IOI Benchmark ---")
    ioi = IOIBenchmark(model, seq_len=10)
    ioi_result = ioi.evaluate()
    print(f"Logit difference: {ioi_result.logit_diff:+.4f}")
    print(f"Accuracy:         {ioi_result.accuracy:.4f}")

    # ------------------------------------------------------------------
    # 2. SAE benchmark
    # ------------------------------------------------------------------
    print("\n--- SAE Benchmark ---")
    tokens = torch.randint(0, 100, (4, 10))
    _, cache = model.run_with_cache(tokens)
    acts = cache["blocks.0.hook_resid_post"].reshape(-1, 32)

    sae_bench = SAEBenchmark(
        sae, model=model, hook_point="blocks.0.hook_resid_post",
    )
    sae_result = sae_bench.evaluate(acts, tokens=tokens)
    print(f"MSE:                 {sae_result.mse:.4f}")
    print(f"Variance explained:  {sae_result.variance_explained:.4f}")
    print(f"L0:                  {sae_result.l0:.2f}")
    print(f"Dead features:       {sae_result.dead_feature_fraction:.4f}")
    print(f"Loss recovered:      {sae_result.loss_recovered:.4f}")
    print(f"Dictionary rank:     {sae_result.dictionary_rank:.2f}")
    print(f"Angular diversity:   {sae_result.angular_diversity:.4f}")
    print(f"Composite score:     {sae_result.composite_score:.4f}")

    # ------------------------------------------------------------------
    # 3. Circuit benchmark
    # ------------------------------------------------------------------
    print("\n--- Circuit Benchmark ---")
    bench = CircuitBenchmark(model)
    tasks = bench.build_tasks(n_per_task=4)
    print(f"Built {len(tasks)} tasks: {[t.name for t in tasks]}")

    def naive_discovery(clean, corrupt, metric):
        # Trivial: return all attn hooks
        circuit = Circuit()
        for name in model.hook_point_names():
            if "attn" in name:
                circuit.add_node(name, score=1.0)
        return circuit

    for task in tasks:
        result = bench.run(task, naive_discovery)
        print(f"\n  Task: {task.name}")
        print(f"    Faithfulness: {result.faithfulness:.4f}")
        print(f"    Precision:    {result.precision:.4f}")
        print(f"    Recall:       {result.recall:.4f}")
        print(f"    F1:           {result.f1:.4f}")

    # ------------------------------------------------------------------
    # 4. Feature dashboards
    # ------------------------------------------------------------------
    print("\n--- Feature Dashboards ---")
    dashboard_acts = torch.randn(30, 8, 32)
    dashboard_tokens = torch.randint(0, 100, (30, 8))

    builder = FeatureDashboardBuilder(sae, model=model)
    dashboards = builder.build(
        dashboard_acts, tokens=dashboard_tokens,
        feature_indices=list(range(5)),
        top_k_examples=5,
        top_k_logits=5,
    )

    for d in dashboards[:3]:
        print(f"\n  Feature {d.feature_idx}:")
        print(f"    Firing rate:     {d.firing_rate:.4f}")
        print(f"    Mean activation: {d.mean_activation:.4f}")
        print(f"    Max activation:  {d.max_activation:.4f}")
        print(f"    Top examples:    {len(d.top_examples)}")
        if d.cooccurring_features:
            co = d.cooccurring_features[0]
            print(f"    Top co-occurring: feature {co[0]} (prob={co[1]:.3f})")

    # ------------------------------------------------------------------
    # 5. Automated labeling
    # ------------------------------------------------------------------
    print("\n--- Automated Feature Labeling ---")
    labeler = AutomatedLabeler(sae)
    token_categories = {
        "low": list(range(0, 20)),
        "mid": list(range(20, 60)),
        "high": list(range(60, 100)),
    }
    labels = labeler.label_all(
        dashboard_acts, tokens=dashboard_tokens,
        token_categories=token_categories,
    )
    label_counts = {}
    for label in labels:
        # Use first 3 words as category key
        key = " ".join(label.label.split()[:3])
        label_counts[key] = label_counts.get(key, 0) + 1

    print("\nLabel distribution:")
    for key, count in sorted(
        label_counts.items(), key=lambda kv: kv[1], reverse=True,
    )[:10]:
        print(f"  {key:<30}: {count}")

    print("\nDone!")


if __name__ == "__main__":
    main()
