"""Automated interpretability pipeline for validating SAE features.

Provides programmatic methods for scoring and validating the
interpretability of learned features without human evaluation.
Implements detection-based scoring, activation prediction, and
consistency checks.

Key open question:
    Can we automatically verify that SAE features are interpretable
    without human judgment? Current automated methods correlate with
    but don't perfectly predict human interpretability ratings.

References:
    - Bills et al., "Language Models Can Explain Neurons in Language
      Models" (OpenAI, 2023)
    - "Scaling Monosemanticity" (Anthropic, 2024)
"""

from mech_interp.auto_interp.scorer import (
    InterpretabilityScorer,
    FeatureInterpretabilityReport,
)
from mech_interp.auto_interp.detector import (
    PatternDetector,
    DetectedPattern,
)
from mech_interp.auto_interp.dashboard import (
    FeatureDashboard,
    FeatureDashboardBuilder,
    MaxActivatingExample,
)
from mech_interp.auto_interp.labeling import (
    AutomatedLabeler,
    FeatureLabel,
)

__all__ = [
    "InterpretabilityScorer",
    "FeatureInterpretabilityReport",
    "PatternDetector",
    "DetectedPattern",
    "FeatureDashboard",
    "FeatureDashboardBuilder",
    "MaxActivatingExample",
    "AutomatedLabeler",
    "FeatureLabel",
]
