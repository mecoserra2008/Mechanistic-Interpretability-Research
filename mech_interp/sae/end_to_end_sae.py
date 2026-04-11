"""End-to-End Sparse Autoencoder training with downstream task loss.

Standard SAEs minimize reconstruction error (MSE to original activations).
However, not all reconstruction directions are equally important for the
downstream task: the SAE might be wasting capacity on irrelevant directions
while under-representing task-critical features.

End-to-end SAEs replace the reconstruction loss with a *downstream KL
divergence*: train the SAE so that when its reconstruction is spliced
back into the model's forward pass, the output distribution matches the
unmodified model. This prioritizes task-relevant directions.

Architecture: same as StandardSAE (encoder -> ReLU -> decoder). The
difference is in the loss:

    Standard loss: MSE(x, x_hat) + l1 * |features|
    E2E loss:      KL(model(x) || model_with_sae(x)) + l1 * |features|

Reference:
    Braun et al., "Identifying Functionally Important Features with
    End-to-End Sparse Dictionary Learning" (2024)
    https://arxiv.org/abs/2405.12241
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint
from mech_interp.sae.config import SAEConfig
from mech_interp.sae.standard_sae import StandardSAE

logger = logging.getLogger(__name__)


class EndToEndSAE(nn.Module):
    """End-to-end trained SAE with downstream KL loss.

    Wraps a standard SAE and replaces the training objective with a
    downstream task loss: minimize KL divergence between the reference
    model's output and the output when the SAE reconstruction is
    spliced in at the SAE's hook point.

    Args:
        cfg: SAE configuration.
        model: HookedTransformer providing the downstream task.
        hook_point: Hook point where the SAE operates.
    """

    def __init__(
        self,
        cfg: SAEConfig,
        model: HookedTransformer,
        hook_point: str,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = model
        self.hook_point = hook_point
        self.sae = StandardSAE(cfg)

        # Freeze the wrapped model -- we only train the SAE
        for p in self.model.parameters():
            p.requires_grad_(False)

    def encode(self, x: Tensor) -> Tensor:
        """Proxy to the underlying SAE encoder."""
        return self.sae.encode(x)

    def decode(self, features: Tensor) -> Tensor:
        """Proxy to the underlying SAE decoder."""
        return self.sae.decode(features)

    @property
    def W_enc(self) -> Tensor:
        return self.sae.W_enc

    @property
    def W_dec(self) -> Tensor:
        return self.sae.W_dec

    @property
    def b_dec(self) -> Tensor:
        return self.sae.b_dec

    def run_with_sae(self, tokens: Tensor) -> Tensor:
        """Forward pass of the model with SAE reconstruction spliced in.

        Args:
            tokens: (batch, seq_len) input tokens.

        Returns:
            (batch, seq_len, d_vocab) logits using the SAE reconstruction
            at the configured hook point.
        """
        sae_ref = self.sae

        def replace_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            original_shape = activation.shape
            flat = (
                activation.reshape(-1, activation.size(-1))
                if activation.dim() == 3 else activation
            )
            features = sae_ref.encode(flat)
            reconstruction = sae_ref.decode(features)
            return reconstruction.reshape(original_shape)

        return self.model.run_with_hooks(
            tokens, fwd_hooks=[(self.hook_point, replace_hook)]
        )

    def compute_e2e_loss(
        self,
        tokens: Tensor,
        kl_coeff: float = 1.0,
    ) -> Dict[str, Tensor]:
        """Compute end-to-end training loss.

        Runs a reference forward pass (no SAE) and a spliced forward
        pass (with SAE reconstruction), then computes KL divergence
        plus sparsity.

        Args:
            tokens: (batch, seq_len) input tokens.
            kl_coeff: Weight of the KL term relative to sparsity.

        Returns:
            Dict with keys kl_loss, l1_loss, total_loss, l0, mse_loss.
        """
        # Reference logits (no SAE intervention)
        with torch.no_grad():
            ref_logits = self.model(tokens)
            _, ref_cache = self.model.run_with_cache(tokens)

        # Spliced logits (with SAE reconstruction)
        spliced_logits = self.run_with_sae(tokens)

        # KL divergence: KL(ref || spliced)
        ref_log_probs = F.log_softmax(ref_logits, dim=-1)
        spliced_log_probs = F.log_softmax(spliced_logits, dim=-1)
        kl = F.kl_div(
            spliced_log_probs,
            ref_log_probs,
            log_target=True,
            reduction="batchmean",
        )

        # Features and sparsity penalty
        flat_acts = ref_cache[self.hook_point]
        if flat_acts.dim() == 3:
            flat_acts = flat_acts.reshape(-1, flat_acts.size(-1))
        features = self.sae.encode(flat_acts)
        l1_loss = features.abs().sum(dim=-1).mean()

        # Reference MSE for diagnostics (not used in loss)
        with torch.no_grad():
            reconstruction = self.sae.decode(features)
            mse_loss = (flat_acts - reconstruction).pow(2).mean()

        total_loss = kl_coeff * kl + self.cfg.l1_coeff * l1_loss
        l0 = (features > 0).float().sum(dim=-1).mean()

        return {
            "kl_loss": kl,
            "l1_loss": l1_loss,
            "mse_loss": mse_loss,
            "total_loss": total_loss,
            "l0": l0,
        }

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Standard SAE-style forward pass on pre-collected activations.

        Args:
            x: (..., d_model) activations.

        Returns:
            (reconstructed, features, loss_dict) as in StandardSAE.
        """
        return self.sae(x)
