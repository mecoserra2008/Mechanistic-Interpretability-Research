"""Safety-focused interpretability: CCS, backdoor detection, sycophancy.

Interpretability tools for AI safety applications:

- **Contrast-Consistent Search (CCS)** (Burns et al. 2023): An
  unsupervised method for discovering "truthfulness" latents by
  searching for directions that are consistent across yes/no
  contrast pairs.
- **Backdoor / Sleeper Agent Detection** (Hubinger et al. 2024):
  Interpretability-based methods for detecting whether a model has
  been trained with hidden backdoors that activate on specific
  triggers.
- **Sycophancy Direction Extraction** (Sharma et al.): Finding the
  direction in activation space that controls whether the model
  agrees with the user vs states its own belief.

References:
    Burns et al., "Discovering Latent Knowledge in Language Models
    Without Supervision" (ICLR 2023)
    Hubinger et al., "Sleeper Agents: Training Deceptive LLMs that
    Persist Through Safety Training" (2024)
    Sharma et al., "Towards Understanding Sycophancy in Language
    Models" (2023)
"""

from mech_interp.safety.ccs import CCS, CCSResult
from mech_interp.safety.backdoor_detection import (
    BackdoorDetector,
    BackdoorReport,
)
from mech_interp.safety.sycophancy import (
    SycophancyAnalyzer,
    SycophancyReport,
)

__all__ = [
    "CCS",
    "CCSResult",
    "BackdoorDetector",
    "BackdoorReport",
    "SycophancyAnalyzer",
    "SycophancyReport",
]
