"""Example 14: Superposition Phase Transition Mapping

Maps the phase diagram of superposition to understand when neural networks
transition from dedicated feature representation to superposition.

Key hypothesis: the transition between dedicated and superposed
representations is a phase transition that depends on:
- Feature sparsity (how often features are active)
- Capacity ratio (n_features / d_hidden)
- Feature importance (how much the loss cares about each feature)
"""

import torch

from mech_interp.superposition.phase_transitions import PhaseTransitionMapper


def main():
    print("=" * 60)
    print("Superposition Phase Transition Mapping")
    print("=" * 60)

    mapper = PhaseTransitionMapper(
        n_training_steps=1000,
        batch_size=128,
        lr=1e-3,
    )

    # ------------------------------------------------------------------
    # 1. Sweep sparsity at fixed capacity
    # ------------------------------------------------------------------
    print("\n--- Sparsity Sweep (n_features=10, d_hidden=5) ---")
    points = mapper.sweep_sparsity(
        n_features=10, d_hidden=5,
        sparsity_values=[0.01, 0.05, 0.1, 0.2, 0.5],
    )

    print(f"{'Sparsity':>10} {'Repr':>5} {'Dim':>6} {'Interf':>8} {'Phase':>15}")
    print("-" * 50)
    for p in points:
        print(
            f"{p.sparsity:10.3f} {p.n_represented:5d} "
            f"{p.mean_dimensionality:6.3f} {p.mean_interference:8.4f} "
            f"{p.phase:>15}"
        )

    # ------------------------------------------------------------------
    # 2. Sweep capacity at fixed sparsity
    # ------------------------------------------------------------------
    print("\n--- Capacity Sweep (d_hidden=5, sparsity=0.05) ---")
    points = mapper.sweep_capacity(
        d_hidden=5, feature_probability=0.05,
        capacity_ratios=[0.5, 1.0, 2.0, 3.0, 5.0],
    )

    print(f"{'Ratio':>6} {'N_feat':>7} {'Repr':>5} {'Dim':>6} {'Interf':>8} {'Phase':>15}")
    print("-" * 55)
    for p in points:
        print(
            f"{p.capacity_ratio:6.1f} {p.n_features:7d} {p.n_represented:5d} "
            f"{p.mean_dimensionality:6.3f} {p.mean_interference:8.4f} "
            f"{p.phase:>15}"
        )

    # ------------------------------------------------------------------
    # 3. Full 2D phase diagram
    # ------------------------------------------------------------------
    print("\n--- 2D Phase Diagram ---")
    diagram = mapper.map_phase_diagram(
        d_hidden=4,
        sparsity_values=[0.01, 0.05, 0.1, 0.3],
        capacity_ratios=[1.0, 2.0, 4.0],
    )

    print(f"Total points: {len(diagram.points)}")
    print(f"Transitions detected: {len(diagram.transitions)}")

    if diagram.phase_matrix:
        print("\nPhase matrix (rows=capacity, cols=sparsity):")
        header = "         " + " ".join(f"{s:>10.3f}" for s in diagram.sparsity_values)
        print(header)
        for i, ratio in enumerate(diagram.capacity_values):
            row = " ".join(f"{p:>10}" for p in diagram.phase_matrix[i])
            print(f"  {ratio:5.1f}x: {row}")

    if diagram.transitions:
        print("\nDetected transitions:")
        for t in diagram.transitions:
            print(
                f"  At sparsity={t.sparsity:.4f}, capacity={t.capacity_ratio:.1f}x: "
                f"{t.from_phase} -> {t.to_phase} ({t.transition_type}, "
                f"jump={t.order_parameter_jump:.3f})"
            )

    if diagram.critical_sparsity:
        print("\nCritical sparsity by capacity ratio:")
        for ratio, sp in sorted(diagram.critical_sparsity.items()):
            print(f"  {ratio:.1f}x: critical sparsity = {sp:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
