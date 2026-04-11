"""Example 22: Minimum Description Length (MDL) Probing.

Demonstrates information-theoretic probing that distinguishes genuine
representation-encoded information from probe memorization. MDL probes
report a *compression ratio* rather than accuracy - how much shorter
the labels become when compressed using the representation vs a
uniform-label baseline.

Key insight: A high-accuracy probe can still be cheating if the probe
has enough capacity to memorize. MDL probing penalizes probes that
require many bits to describe their own parameters.
"""

import torch

from mech_interp.probing import MDLProbe


def main() -> None:
    print("=" * 60)
    print("MDL (Information-Theoretic) Probing")
    print("=" * 60)

    n_samples = 300
    d_model = 16
    n_classes = 4

    # ------------------------------------------------------------------
    # 1. Generate informative data
    # ------------------------------------------------------------------
    print("\n--- Setup: Informative vs Random Data ---")

    # Informative: activations encode the label in a few dimensions
    labels_info = torch.randint(0, n_classes, (n_samples,))
    acts_info = torch.randn(n_samples, d_model)
    for c in range(n_classes):
        mask = labels_info == c
        acts_info[mask, c] += 4.0  # Inject strong signal per class

    # Random: activations have no information about labels
    labels_rand = torch.randint(0, n_classes, (n_samples,))
    acts_rand = torch.randn(n_samples, d_model)

    print(f"Informative dataset: {n_samples} samples, d_model={d_model}")
    print(f"Random baseline:     {n_samples} samples, d_model={d_model}")

    # ------------------------------------------------------------------
    # 2. Online (prequential) MDL probing
    # ------------------------------------------------------------------
    print("\n--- Online (Prequential) MDL Code ---")
    probe = MDLProbe(d_model=d_model, n_classes=n_classes, lr=0.1)

    report_info = probe.online_code(
        acts_info, labels_info,
        min_block=20, epochs_per_block=50,
    )
    report_rand = probe.online_code(
        acts_rand, labels_rand,
        min_block=20, epochs_per_block=50,
    )

    print(f"{'Dataset':>15} {'Uniform':>10} {'Probe':>10} {'Ratio':>8} {'Acc':>6}")
    print("-" * 52)
    print(
        f"{'Informative':>15} {report_info.uniform_codelength:>10.1f} "
        f"{report_info.probe_codelength:>10.1f} "
        f"{report_info.compression_ratio:>8.2f} "
        f"{report_info.accuracy:>6.3f}"
    )
    print(
        f"{'Random':>15} {report_rand.uniform_codelength:>10.1f} "
        f"{report_rand.probe_codelength:>10.1f} "
        f"{report_rand.compression_ratio:>8.2f} "
        f"{report_rand.accuracy:>6.3f}"
    )

    print(f"\nInformative compression reduction: "
          f"{report_info.codelength_reduction_bits:.1f} bits saved")
    print(f"Random compression reduction:      "
          f"{report_rand.codelength_reduction_bits:.1f} bits saved")

    # ------------------------------------------------------------------
    # 3. Prequential loss curve
    # ------------------------------------------------------------------
    print("\n--- Informative: Prequential Loss Curve ---")
    print(f"{'Block':>6} {'Size':>6} {'Bits':>10}")
    print("-" * 26)
    for i, (size, bits) in enumerate(
        zip(report_info.block_sizes, report_info.prequential_losses)
    ):
        print(f"{i+1:>6} {size:>6} {bits:>10.2f}")

    # ------------------------------------------------------------------
    # 4. Variational MDL code
    # ------------------------------------------------------------------
    print("\n--- Variational MDL Code ---")
    var_info = probe.variational_code(acts_info, labels_info, epochs=100)
    var_rand = probe.variational_code(acts_rand, labels_rand, epochs=100)

    print(f"{'Dataset':>15} {'Uniform':>10} {'VarCode':>10} {'Ratio':>8} {'Acc':>6}")
    print("-" * 52)
    print(
        f"{'Informative':>15} {var_info.uniform_codelength:>10.1f} "
        f"{var_info.probe_codelength:>10.1f} "
        f"{var_info.compression_ratio:>8.2f} "
        f"{var_info.accuracy:>6.3f}"
    )
    print(
        f"{'Random':>15} {var_rand.uniform_codelength:>10.1f} "
        f"{var_rand.probe_codelength:>10.1f} "
        f"{var_rand.compression_ratio:>8.2f} "
        f"{var_rand.accuracy:>6.3f}"
    )

    # ------------------------------------------------------------------
    # 5. Interpretation
    # ------------------------------------------------------------------
    print("\n--- Interpretation ---")
    if report_info.compression_ratio > report_rand.compression_ratio:
        delta = report_info.compression_ratio - report_rand.compression_ratio
        print(
            f"The representation encodes the label: "
            f"compression ratio is {delta:.2f}x higher for informative data."
        )
    else:
        print("No clear evidence that the representation encodes the label.")

    print("\nDone!")


if __name__ == "__main__":
    main()
