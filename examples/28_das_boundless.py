"""Example 28: Distributed Alignment Search (DAS) and Boundless DAS.

DAS learns an orthogonal rotation of hidden activations so that a
small subspace aligns with a hypothesized causal variable. Boundless
DAS is a scalable variant that uses a learnable mask instead of a
full rotation.
"""

import torch

from mech_interp.das import (
    DASTrainer, DASConfig, BoundlessDAS, CausalAbstractionVerifier,
)
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig


def main() -> None:
    print("=" * 60)
    print("Distributed Alignment Search (DAS)")
    print("=" * 60)

    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    model = HookedTransformer(cfg)

    source = torch.randint(0, 50, (4, 10))
    target = torch.randint(50, 100, (4, 10))
    metric_fn = lambda logits: logits[:, -1, :5].sum()

    # ------------------------------------------------------------------
    # 1. Standard DAS with full rotation
    # ------------------------------------------------------------------
    print("\n--- DAS Training (full rotation) ---")
    das_cfg = DASConfig(
        d_model=32, subspace_dim=4,
        hook_point="blocks.0.hook_resid_post",
        lr=1e-2, n_steps=20,
    )
    trainer = DASTrainer(model, das_cfg)
    das_result = trainer.train(source, target, metric_fn, expected_metric=0.0)
    print(f"Initial loss: {das_result.loss_history[0]:.4f}")
    print(f"Final loss:   {das_result.loss_history[-1]:.4f}")
    print(f"Alignment accuracy: {das_result.alignment_accuracy:.4f}")

    # Verify rotation is orthogonal
    R = das_result.rotation
    identity_error = (R @ R.T - torch.eye(32)).norm().item()
    print(f"Orthogonality error (|R R^T - I|): {identity_error:.2e}")

    # ------------------------------------------------------------------
    # 2. Boundless DAS with learnable mask
    # ------------------------------------------------------------------
    print("\n--- Boundless DAS Training ---")
    bdas = BoundlessDAS(
        model,
        hook_point="blocks.0.hook_resid_post",
        lr=5e-2,
    )
    bdas_result = bdas.train(
        source_batches=[source, source],
        target_batches=[target, target],
        metric_fn=metric_fn,
        expected_metrics=[0.0, 0.0],
        n_steps=20,
    )
    print(f"Active mask dimensions: {bdas_result.active_dims} / 32")
    print(f"Final loss: {bdas_result.final_loss:.4f}")
    print(f"Mask stats: mean={bdas_result.mask.mean().item():.3f}, "
          f"max={bdas_result.mask.max().item():.3f}")

    # ------------------------------------------------------------------
    # 3. Causal abstraction verification
    # ------------------------------------------------------------------
    print("\n--- Causal Abstraction Verification ---")
    mask = (bdas_result.mask > 0.5).float()
    verifier = CausalAbstractionVerifier(
        model, "blocks.0.hook_resid_post", mask,
    )
    report = verifier.verify(
        input_pairs=[(source, target), (source, target)],
        expected_metrics=[0.0, 0.0],
        metric_fn=metric_fn,
        tolerance=5.0,
    )
    print(f"Tests: {report.n_tests}")
    print(f"Consistent: {report.n_consistent}")
    print(f"Consistency rate: {report.consistency_rate:.4f}")
    print(f"Passes verification: {report.passes_verification}")

    print("\nDone!")


if __name__ == "__main__":
    main()
