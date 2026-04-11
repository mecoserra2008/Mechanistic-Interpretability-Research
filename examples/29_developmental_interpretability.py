"""Example 29: Developmental interpretability (grokking, LLC, feature formation).

Demonstrates tools for studying how models learn during training:
1. Grokking detection: sudden generalization after memorization
2. Local Learning Coefficient (LLC): complexity measure from SLT
3. Feature formation tracking across checkpoints
"""

import torch
import torch.nn as nn

from mech_interp.development import (
    GrokkingAnalyzer,
    LocalLearningCoefficient,
    FeatureFormationTracker,
)


def main() -> None:
    print("=" * 60)
    print("Developmental Interpretability")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Grokking detection
    # ------------------------------------------------------------------
    print("\n--- Grokking Detection ---")
    analyzer = GrokkingAnalyzer(
        memorization_threshold=0.95,
        generalization_threshold=0.9,
        min_gap=50,
    )

    # Simulate a grokking curve
    train_acc = [min(1.0, 0.3 + 0.01 * i) for i in range(300)]
    test_acc = [0.1] * 200 + [min(1.0, 0.1 + 0.02 * (i - 200)) for i in range(100)]

    report = analyzer.analyze_curves(train_acc, test_acc)
    print(f"Has grokked:          {report.has_grokked}")
    print(f"Memorization end:     step {report.memorization_end}")
    print(f"Generalization start: step {report.generalization_start}")
    print(f"Grok step:            step {report.grok_step}")

    # Phase-transition detection in the test curve
    transitions = analyzer.detect_phase_transitions(test_acc, sensitivity=2.0)
    print(f"Detected phase transitions: {transitions[:5]}")

    # ------------------------------------------------------------------
    # 2. Local Learning Coefficient
    # ------------------------------------------------------------------
    print("\n--- Local Learning Coefficient (LLC) ---")
    llc = LocalLearningCoefficient(n_samples=10, step_size=1e-4)

    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    x = torch.randn(64, 16)
    y = torch.randn(64, 4)

    # Brief training to reach a "minimum"
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(50):
        opt.zero_grad()
        ((model(x) - y) ** 2).mean().backward()
        opt.step()

    def loss_fn(m):
        return ((m(x) - y) ** 2).mean()

    result = llc.estimate(model, loss_fn)
    print(f"LLC estimate:           {result.llc_estimate:.6f}")
    print(f"Loss at minimum:        {result.loss_at_minimum:.6f}")
    print(f"Mean perturbed loss:    {result.mean_perturbed_loss:.6f}")
    print(f"Samples used:           {result.n_samples}")

    # ------------------------------------------------------------------
    # 3. Feature formation tracking
    # ------------------------------------------------------------------
    print("\n--- Feature Formation Tracking ---")
    tracker = FeatureFormationTracker(
        stability_threshold=0.8, window_size=1,
    )

    # Create SAE decoder checkpoints: some features stable, some noisy
    d_sae, d_model = 16, 32
    stable_features = torch.randn(4, d_model)
    stable_features = stable_features / stable_features.norm(dim=1, keepdim=True)

    checkpoints = []
    for step in range(6):
        W = torch.randn(d_sae, d_model) * 0.5
        # First 4 features stable across all checkpoints
        W[:4] = stable_features + 0.02 * torch.randn(4, d_model)
        # Feature 5 stabilizes at step 3
        if step >= 3:
            W[4] = torch.randn(d_model) * 0.1 + stable_features[0]
        checkpoints.append(W)

    events = tracker.track(checkpoints)
    print(f"Formation events detected: {len(events)}")
    for event in events[:5]:
        print(f"  Feature {event.feature_idx}: formed at step "
              f"{event.formation_step}, stability={event.stability_score:.4f}")

    rates = tracker.compute_formation_rate(checkpoints)
    print(f"\nFormation rate per step: {rates}")

    print("\nDone!")


if __name__ == "__main__":
    main()
