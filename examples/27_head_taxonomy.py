"""Example 27: Automatic Attention Head Taxonomy.

Classifies every attention head in a model by its functional role
(copy, induction, previous-token, successor, attention-sink, etc.)
using behavioral signatures computed from attention patterns.
"""

import torch

from mech_interp.attention import HeadTaxonomy
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig


def main() -> None:
    print("=" * 60)
    print("Automatic Attention Head Taxonomy")
    print("=" * 60)

    cfg = TransformerConfig(
        d_model=48, n_layers=4, n_heads=4,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    model = HookedTransformer(cfg)

    taxonomy = HeadTaxonomy(model, category_threshold=0.2)

    # ------------------------------------------------------------------
    # 1. Classify every head
    # ------------------------------------------------------------------
    print("\n--- Classifying All Heads ---")
    report = taxonomy.classify_all(n_samples=4, seq_len=12)

    print(f"\nTotal heads: {len(report.classifications)}")
    print("\nCategory counts:")
    for category, count in sorted(
        report.category_counts.items(), key=lambda kv: kv[1], reverse=True,
    ):
        bar = "*" * count
        print(f"  {category:>18}: {count:3d} {bar}")

    # ------------------------------------------------------------------
    # 2. Inspect a few heads
    # ------------------------------------------------------------------
    print("\n--- Top Per-Category Heads ---")
    categories_seen: set = set()
    for c in sorted(
        report.classifications,
        key=lambda x: max(x.scores.values()),
        reverse=True,
    ):
        if c.category in categories_seen:
            continue
        categories_seen.add(c.category)
        print(f"\n  Layer {c.layer}, Head {c.head}: {c.category}")
        for cat, score in sorted(
            c.scores.items(), key=lambda kv: kv[1], reverse=True,
        )[:3]:
            print(f"    {cat:>18}: {score:.4f}")

    # ------------------------------------------------------------------
    # 3. Detect attention sinks specifically
    # ------------------------------------------------------------------
    print("\n--- Attention Sinks ---")
    sinks = taxonomy.detect_attention_sinks(sink_threshold=0.4)
    if sinks:
        for layer, head in sinks:
            print(f"  Sink head: L{layer}H{head}")
    else:
        print("  No attention sinks detected (at threshold 0.4)")

    # ------------------------------------------------------------------
    # 4. Detect successor heads
    # ------------------------------------------------------------------
    print("\n--- Successor Heads ---")
    ordinal_tokens = torch.arange(10, 22).repeat(2, 1)
    metric_fn = lambda logits: logits[:, -1, :5].sum()
    successors = taxonomy.detect_successor_heads(ordinal_tokens, metric_fn)
    if successors:
        for layer, head, score in successors[:3]:
            print(f"  L{layer}H{head}: successor_score={score:.4f}")
    else:
        print("  No successor heads detected")

    print("\nDone!")


if __name__ == "__main__":
    main()
