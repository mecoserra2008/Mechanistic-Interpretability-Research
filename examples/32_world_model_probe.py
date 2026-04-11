"""Example 32: World Model Probing.

Probes whether a model has learned an internal world state
representation, following the Othello-GPT methodology.
"""

import torch

from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.probing import WorldModelProbe


def main() -> None:
    print("=" * 60)
    print("World Model Probing")
    print("=" * 60)

    cfg = TransformerConfig(
        d_model=48, n_layers=4, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    model = HookedTransformer(cfg)

    # Simulated world-state labels: 4 possible states
    n_classes = 4
    tokens = torch.randint(0, 100, (20, 10))
    state_labels = torch.randint(0, n_classes, (20, 10))

    # ------------------------------------------------------------------
    # 1. Train linear probes at every layer
    # ------------------------------------------------------------------
    print("\n--- Training Layer-Wise Probes ---")
    probe = WorldModelProbe(model)
    report = probe.train_layer_probes(
        tokens, state_labels, n_classes=n_classes, epochs=20,
    )

    print(f"\n{'Layer':>6} {'Accuracy':>10} {'Linearity':>12}")
    print("-" * 32)
    for layer, acc in sorted(report.layer_accuracies.items()):
        lin = report.linearity_scores.get(layer, 0.0)
        print(f"{layer:>6} {acc:>10.4f} {lin:>12.4f}")

    print(f"\nBest layer: {report.best_layer}")
    print(f"Best accuracy: {report.best_accuracy:.4f}")

    # ------------------------------------------------------------------
    # 2. Causal intervention on the world state
    # ------------------------------------------------------------------
    print("\n--- Causal Intervention ---")
    target_state = torch.zeros(n_classes)
    target_state[0] = 1.0  # Try to force state 0

    metric_fn = lambda logits: logits[:, -1, :10].sum()
    effect = probe.causal_intervention(
        tokens, report.best_layer, target_state, metric_fn,
    )
    print(f"Causal intervention effect: {effect:.4f}")
    print("(this measures how much the output changes when we push")
    print(" activations in the direction that should encode state 0)")

    print("\nDone!")


if __name__ == "__main__":
    main()
