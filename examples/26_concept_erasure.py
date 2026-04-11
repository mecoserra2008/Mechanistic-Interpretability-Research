"""Example 26: Concept erasure (LEACE, INLP, Rank-1).

Compares three concept-erasure methods on a synthetic dataset where
a specific dimension encodes the concept. After erasure, the concept
should be unrecoverable while the rest of the representation is
preserved.
"""

import torch

from mech_interp.representations import (
    LEACEEraser, INLPEraser, Rank1Eraser,
)


def main() -> None:
    print("=" * 60)
    print("Concept Erasure: LEACE vs INLP vs Rank-1")
    print("=" * 60)

    # Synthetic data: 200 examples, 16 dimensions, 2 classes
    # The concept lives in dimension 0
    torch.manual_seed(42)
    n, d = 200, 16
    labels = torch.randint(0, 2, (n,))
    acts = torch.randn(n, d)
    acts[labels == 1, 0] += 3.0  # strong signal in dim 0
    acts[labels == 1, 1] += 1.0  # weaker signal in dim 1

    def recoverable_accuracy(a: torch.Tensor, lab: torch.Tensor) -> float:
        """Quick probe accuracy via least-squares."""
        y = lab.float() * 2 - 1
        w = torch.linalg.lstsq(a, y.unsqueeze(-1)).solution.squeeze(-1)
        preds = (a @ w > 0).long()
        return (preds == lab).float().mean().item()

    baseline = recoverable_accuracy(acts, labels)
    print(f"\nBaseline probe accuracy: {baseline:.4f}")

    # ------------------------------------------------------------------
    # 1. LEACE
    # ------------------------------------------------------------------
    print("\n--- LEACE ---")
    leace = LEACEEraser()
    leace.fit(acts, labels)
    erased_leace = leace.transform(acts)
    acc_leace = recoverable_accuracy(erased_leace, labels)
    distortion_leace = (acts - erased_leace).norm() / acts.norm()
    print(f"Probe accuracy after LEACE: {acc_leace:.4f}")
    print(f"Relative distortion:        {distortion_leace:.4f}")

    # ------------------------------------------------------------------
    # 2. INLP
    # ------------------------------------------------------------------
    print("\n--- INLP ---")
    inlp = INLPEraser(max_iterations=5, min_accuracy=0.55)
    inlp.fit(acts, labels)
    erased_inlp = inlp.transform(acts)
    acc_inlp = recoverable_accuracy(erased_inlp, labels)
    distortion_inlp = (acts - erased_inlp).norm() / acts.norm()
    print(f"Iterations run: {len(inlp.projections)}")
    print(f"Probe accuracy after INLP:  {acc_inlp:.4f}")
    print(f"Relative distortion:        {distortion_inlp:.4f}")

    # ------------------------------------------------------------------
    # 3. Rank-1 ablation
    # ------------------------------------------------------------------
    print("\n--- Rank-1 Ablation ---")
    rank1 = Rank1Eraser()
    rank1.fit(acts, labels)
    erased_rank1 = rank1.transform(acts)
    acc_rank1 = recoverable_accuracy(erased_rank1, labels)
    distortion_rank1 = (acts - erased_rank1).norm() / acts.norm()
    print(f"Probe accuracy after Rank-1: {acc_rank1:.4f}")
    print(f"Relative distortion:         {distortion_rank1:.4f}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n--- Summary (lower accuracy + lower distortion = better) ---")
    print(f"{'Method':<10} {'Accuracy':>10} {'Distortion':>12}")
    print("-" * 34)
    print(f"{'Baseline':<10} {baseline:>10.4f} {'0.0000':>12}")
    print(f"{'LEACE':<10} {acc_leace:>10.4f} {distortion_leace:>12.4f}")
    print(f"{'INLP':<10} {acc_inlp:>10.4f} {distortion_inlp:>12.4f}")
    print(f"{'Rank-1':<10} {acc_rank1:>10.4f} {distortion_rank1:>12.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
