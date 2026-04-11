"""Example 24: Attribution Patching (AtP*).

Standard activation patching requires one forward pass per component,
which is O(n) in the number of components. Attribution patching
approximates this effect in a single forward+backward pass via the
first-order Taylor expansion, making it tractable for large models.
"""

import torch

from mech_interp.activation_patching import AttributionPatcher
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig


def main() -> None:
    print("=" * 60)
    print("Attribution Patching (AtP*)")
    print("=" * 60)

    cfg = TransformerConfig(
        d_model=48, n_layers=3, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    model = HookedTransformer(cfg)
    clean = torch.randint(0, 50, (2, 10))
    corrupt = torch.randint(50, 100, (2, 10))
    metric_fn = lambda logits: logits[:, -1, :5].sum()

    ap = AttributionPatcher(model)

    # ------------------------------------------------------------------
    # 1. First-order attribution
    # ------------------------------------------------------------------
    print("\n--- First-Order Attribution ---")
    result = ap.patch_all(clean, corrupt, metric_fn)
    print(f"Total components scored: {len(result.scores)}")
    print(f"Total attribution mass:   {result.total_attribution:.4f}")
    print("\nTop 5 components:")
    for name in result.top_components[:5]:
        print(f"  {name}: {result.scores[name]:+.4f}")

    # ------------------------------------------------------------------
    # 2. Hook-filtered attribution (attention only)
    # ------------------------------------------------------------------
    print("\n--- Attention-only Attribution ---")
    attn_result = ap.patch_all(
        clean, corrupt, metric_fn,
        hook_filter=lambda n: "attn" in n,
    )
    print(f"Attention components: {len(attn_result.scores)}")
    for name in attn_result.top_components[:3]:
        print(f"  {name}: {attn_result.scores[name]:+.4f}")

    # ------------------------------------------------------------------
    # 3. Integrated gradients attribution (higher fidelity)
    # ------------------------------------------------------------------
    print("\n--- Integrated Gradients Attribution (5 steps) ---")
    ig_result = ap.patch_with_integrated_gradients(
        clean, corrupt, metric_fn, n_steps=5,
    )
    print(f"Total components: {len(ig_result.scores)}")
    print(f"Total attribution: {ig_result.total_attribution:.4f}")
    print("\nTop 5 by IG score:")
    for name in ig_result.top_components[:5]:
        print(f"  {name}: {ig_result.scores[name]:+.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
