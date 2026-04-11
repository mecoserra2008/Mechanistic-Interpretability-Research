"""Example 20: Refusal Direction Extraction & Directional Ablation.

Discovers a single direction that mediates a high-level behavior
(simulated here as a contrast between two prompt sets) and then
permanently removes it from the model by projecting it out of every
writing weight matrix.

Key insight: Unlike activation steering (which modifies activations at
inference time), directional ablation modifies weights and is permanent.
"""

import torch

from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.steering import RefusalDirectionFinder, DirectionalAblator


def main() -> None:
    print("=" * 60)
    print("Refusal Direction Extraction & Directional Ablation")
    print("=" * 60)

    # Setup a small model
    cfg = TransformerConfig(
        d_model=48, n_layers=3, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    model = HookedTransformer(cfg)

    # Simulated contrastive prompts (in practice these would be harmful
    # vs harmless instructions for a chat model)
    behavior_tokens = torch.randint(0, 50, (8, 10))
    control_tokens = torch.randint(50, 100, (8, 10))
    behavior_score_fn = lambda logits: logits[:, -1, :20].sum()

    # ------------------------------------------------------------------
    # 1. Find candidate directions
    # ------------------------------------------------------------------
    print("\n--- Finding Candidate Directions ---")
    finder = RefusalDirectionFinder(model)
    candidates = finder.find_direction(
        behavior_tokens,
        control_tokens,
        behavior_score_fn,
    )
    print(f"Found {len(candidates)} candidate directions")
    print(f"\n{'Layer':>6} {'Hook Point':>35} {'Suppress':>10} {'Damage':>8} {'Score':>8}")
    print("-" * 72)
    for cand in candidates[:5]:
        name = cand.hook_point[-32:]
        print(
            f"{cand.layer:>6} {name:>35} "
            f"{cand.behavior_suppression:>10.4f} "
            f"{cand.control_damage:>8.4f} "
            f"{cand.score:>8.4f}"
        )

    # ------------------------------------------------------------------
    # 2. Select the best direction
    # ------------------------------------------------------------------
    if not candidates:
        print("No candidates found")
        return

    best = candidates[0]
    print(f"\n--- Selected Direction ---")
    print(f"Layer: {best.layer}")
    print(f"Hook: {best.hook_point}")
    print(f"Direction norm: {best.direction.norm().item():.4f}")
    print(f"Score: {best.score:.4f}")

    # ------------------------------------------------------------------
    # 3. Permanent directional ablation
    # ------------------------------------------------------------------
    print("\n--- Applying Directional Ablation ---")
    ablator = DirectionalAblator(model)
    report = ablator.ablate(
        best.direction,
        hook_point=best.hook_point,
        behavior_score_fn=behavior_score_fn,
        behavior_tokens=behavior_tokens,
        control_tokens=control_tokens,
    )
    print(f"Weight matrices modified: {report.n_weights_modified}")
    print(f"Behavior before: {report.behavior_before:.4f}")
    print(f"Behavior after:  {report.behavior_after:.4f}")
    print(f"Control before:  {report.control_before:.4f}")
    print(f"Control after:   {report.control_after:.4f}")
    print(f"Suppression fraction: {report.suppression_fraction:.4f}")

    # ------------------------------------------------------------------
    # 4. Verify projection is zero
    # ------------------------------------------------------------------
    print("\n--- Verifying Directional Zero-Out ---")
    direction = report.direction
    for name, module in model.named_modules():
        if hasattr(module, "W_O"):
            proj = (module.W_O.data @ direction).abs().max().item()
            print(f"  {name}.W_O projection onto direction: {proj:.2e}")
            break

    # ------------------------------------------------------------------
    # 5. Restore for comparison
    # ------------------------------------------------------------------
    print("\n--- Restoring Original Weights ---")
    ablator.restore()
    restored_behavior = behavior_score_fn(model(behavior_tokens)).item()
    print(f"Restored behavior score: {restored_behavior:.4f}")
    print(f"(original was: {report.behavior_before:.4f})")

    print("\nDone!")


if __name__ == "__main__":
    main()
