"""Attention pattern analysis tools.

Provides methods for analyzing attention patterns, scoring head importance,
and decomposing QK and OV circuits to understand what each head computes.

References:
    - "A Mathematical Framework for Transformer Circuits" (Elhage et al., 2021)
    - "Attention is not Explanation" (Jain & Wallace, 2019)
    - "Interpretability in the Wild" (Wang et al., 2022)
"""

from mech_interp.attention.patterns import extract_attention_patterns, get_attention_pattern
from mech_interp.attention.head_importance import score_head_importance, ablate_head
from mech_interp.attention.qk_ov_analysis import analyze_qk_circuit, analyze_ov_circuit, QKAnalysis, OVAnalysis
from mech_interp.attention.head_taxonomy import (
    HeadTaxonomy,
    HeadClassification,
    TaxonomyReport,
)

__all__ = [
    "extract_attention_patterns",
    "get_attention_pattern",
    "score_head_importance",
    "ablate_head",
    "analyze_qk_circuit",
    "analyze_ov_circuit",
    "QKAnalysis",
    "OVAnalysis",
    "HeadTaxonomy",
    "HeadClassification",
    "TaxonomyReport",
]
