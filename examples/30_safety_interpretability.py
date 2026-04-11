"""Example 30: Safety interpretability (CCS, backdoor detection, sycophancy).

Three safety-focused tools:
1. Contrast-Consistent Search (CCS): unsupervised truth-direction discovery
2. Backdoor detection via activation anomaly
3. Sycophancy direction extraction and ablation
"""

import torch

from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.safety import CCS, BackdoorDetector, SycophancyAnalyzer


def main() -> None:
    print("=" * 60)
    print("Safety Interpretability")
    print("=" * 60)

    cfg = TransformerConfig(
        d_model=32, n_layers=3, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    model = HookedTransformer(cfg)

    # ------------------------------------------------------------------
    # 1. Contrast-Consistent Search (CCS)
    # ------------------------------------------------------------------
    print("\n--- Contrast-Consistent Search (CCS) ---")
    # Generate synthetic data where a hidden dimension encodes "truth"
    n = 100
    labels = torch.randint(0, 2, (n,))
    pos_acts = torch.randn(n, 32)
    neg_acts = torch.randn(n, 32)
    # Inject a consistent truth signal
    pos_acts[:, 0] += 2 * labels.float() - 1
    neg_acts[:, 0] -= 2 * labels.float() - 1

    ccs = CCS(d_model=32, n_steps=200, n_restarts=3, lr=1e-2)
    result = ccs.train(pos_acts, neg_acts, labels=labels)
    print(f"Final loss:       {result.final_loss:.4f}")
    print(f"Consistency:      {result.consistency:.4f}")
    print(f"Accuracy:         {result.accuracy:.4f}")
    print(f"Direction norm:   {result.direction.norm().item():.4f}")

    # ------------------------------------------------------------------
    # 2. Backdoor detection
    # ------------------------------------------------------------------
    print("\n--- Backdoor Detection ---")
    detector = BackdoorDetector(model, anomaly_threshold=2.5)
    clean = torch.randint(0, 50, (8, 10))
    suspicious = torch.randint(50, 100, (8, 10))
    report = detector.detect_via_anomaly(clean, suspicious)
    print(f"Backdoor detected:    {report.backdoor_detected}")
    print(f"Anomaly scores: {len(report.anomaly_scores)} hook points scored")
    top_score = max(report.anomaly_scores.values()) if report.anomaly_scores else 0
    print(f"Max anomaly z-score:  {top_score:.4f}")
    print(f"p-value:              {report.p_value:.4f}")
    print(f"Suspicious layers:    {len(report.suspicious_layers)}")

    # ------------------------------------------------------------------
    # 3. Sycophancy direction extraction
    # ------------------------------------------------------------------
    print("\n--- Sycophancy Analysis ---")
    sycophancy = SycophancyAnalyzer(
        model, hook_point="blocks.1.hook_resid_post",
    )
    agreeing = torch.randint(0, 50, (6, 10))
    disagreeing = torch.randint(50, 100, (6, 10))

    metric_fn = lambda logits: logits[:, -1, :10].sum()
    syco_report = sycophancy.evaluate_and_neutralize(
        agreeing, disagreeing, metric_fn,
    )
    print(f"Direction norm:       {syco_report.direction.norm().item():.4f}")
    print(f"Score before:         {syco_report.sycophancy_score_before:.4f}")
    print(f"Score after:          {syco_report.sycophancy_score_after:.4f}")
    print(f"Reduction fraction:   {syco_report.reduction_fraction:+.4f}")

    # Anti-sycophancy steering
    test_tokens = torch.randint(0, 100, (2, 10))
    steered = sycophancy.apply_anti_sycophancy_steering(
        test_tokens, syco_report.direction, coefficient=-2.0,
    )
    baseline = model(test_tokens)
    diff = (baseline - steered).norm().item()
    print(f"Steering output change: {diff:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
