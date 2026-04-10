"""Tuned Lens: learnable affine transforms for intermediate predictions.

Improves on the logit lens by learning a per-layer affine transformation
that corrects for representational drift across layers. Each layer gets
its own weight matrix and bias that map that layer's residual stream into
the space expected by the final LayerNorm and Unembed.

Reference:
    "Eliciting Latent Predictions from Transformers with the Tuned Lens"
    (Belrose et al., 2023) - https://arxiv.org/abs/2303.08112
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mech_interp.models.components import LayerNorm, Unembed
from mech_interp.models.hooked_transformer import HookedTransformer


class TunedLens(nn.Module):
    """Tuned Lens: learnable affine transform per layer before projecting to vocabulary.

    Improves on logit lens by learning a per-layer affine transformation that
    corrects for representational drift across layers. Each layer's lens is
    initialized to the identity, so an untrained TunedLens behaves like a
    logit lens.

    Reference: "Eliciting Latent Predictions from Transformers with the Tuned Lens"
    (Belrose et al., 2023) - https://arxiv.org/abs/2303.08112

    Example:
        model = HookedTransformer.from_pretrained("gpt2")
        lens = TunedLens(model)
        lens.train_lens(model, token_dataset, epochs=5, lr=1e-3)
        logits_by_layer = lens.run(model, tokens)
    """

    def __init__(self, model: HookedTransformer) -> None:
        """Create learnable W_lens and b_lens for each layer.

        Each layer gets a weight matrix initialized to the identity and
        a bias initialized to zero, so the untrained lens is equivalent
        to the standard logit lens.

        Args:
            model: A HookedTransformer whose architecture dimensions
                   and final projection layers will be used.
        """
        super().__init__()
        self.n_layers: int = model.cfg.n_layers
        self.d_model: int = model.cfg.d_model

        # Store references to the model's final projection layers
        self.ln_final: LayerNorm = model.ln_final
        self.unembed: Unembed = model.unembed

        # Learnable per-layer affine transforms, initialized to identity
        self.W_lens = nn.ParameterList([
            nn.Parameter(torch.eye(self.d_model))
            for _ in range(self.n_layers)
        ])
        self.b_lens = nn.ParameterList([
            nn.Parameter(torch.zeros(self.d_model))
            for _ in range(self.n_layers)
        ])

    def forward(self, resid: Tensor, layer_idx: int) -> Tensor:
        """Apply tuned lens at a specific layer.

        Applies the learned affine transform for the given layer, then
        projects through the final LayerNorm and Unembed to obtain logits.

        Args:
            resid: (..., d_model) residual stream tensor from the given layer.
            layer_idx: Index of the layer this residual stream came from.

        Returns:
            (..., d_vocab) logits tensor after the tuned lens projection.
        """
        # Affine transform: W_lens @ resid + b_lens
        transformed = resid @ self.W_lens[layer_idx].T + self.b_lens[layer_idx]
        # Project through final layer norm and unembed
        normed = self.ln_final(transformed)
        return self.unembed(normed)

    def train_lens(
        self,
        model: HookedTransformer,
        token_dataset: Tensor,
        epochs: int = 5,
        lr: float = 1e-3,
    ) -> Dict[str, list]:
        """Train the lens parameters.

        For each layer, minimizes the KL divergence between the tuned lens
        prediction and the final model output. The model's parameters are
        frozen; only the lens parameters (W_lens and b_lens) are updated.

        Args:
            model: The HookedTransformer to train against. Its parameters
                   are not modified.
            token_dataset: (n_samples, seq_len) integer tensor of token IDs
                           used as training data.
            epochs: Number of training epochs.
            lr: Learning rate for the Adam optimizer.

        Returns:
            Dict with key ``"loss_history"`` containing a list of
            per-epoch average loss values.
        """
        # Freeze model parameters -- only train lens parameters
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        # Only optimize the lens parameters (W_lens and b_lens)
        optimizer = torch.optim.Adam(
            list(self.W_lens.parameters()) + list(self.b_lens.parameters()),
            lr=lr,
        )

        loss_history: list = []

        for epoch in range(epochs):
            epoch_loss = 0.0

            # Run model and cache residual streams
            with torch.no_grad():
                logits, cache = model.run_with_cache(
                    token_dataset,
                    names_filter=lambda name: name.endswith("hook_resid_post"),
                )
                # Target distribution from the final model output
                target_log_probs = F.log_softmax(logits, dim=-1)

            # Train each layer's lens
            for layer_idx in range(self.n_layers):
                hook_name = f"blocks.{layer_idx}.hook_resid_post"
                resid = cache[hook_name].detach()

                # Forward through tuned lens
                lens_logits = self.forward(resid, layer_idx)
                lens_log_probs = F.log_softmax(lens_logits, dim=-1)

                # KL divergence: KL(target || lens)
                # = sum(target * (log(target) - log(lens)))
                target_probs = target_log_probs.exp()
                kl_loss = F.kl_div(
                    lens_log_probs,
                    target_probs,
                    reduction="batchmean",
                    log_target=False,
                )

                optimizer.zero_grad()
                kl_loss.backward()
                optimizer.step()

                epoch_loss += kl_loss.item()

            avg_loss = epoch_loss / self.n_layers
            loss_history.append(avg_loss)

        # Restore model parameter gradients
        for param in model.parameters():
            param.requires_grad_(True)

        return {"loss_history": loss_history}

    @torch.no_grad()
    def run(self, model: HookedTransformer, tokens: Tensor) -> Dict[int, Tensor]:
        """Get tuned predictions at each layer.

        Runs the model with caching, then applies the learned per-layer
        affine transform followed by ln_final and unembed at each layer.

        Args:
            model: The HookedTransformer to run.
            tokens: (batch, seq_len) integer tensor of token IDs.

        Returns:
            Dict mapping layer_idx -> (batch, seq, vocab) logits tensor,
            where each entry contains the tuned lens projection at that layer.
        """
        _, cache = model.run_with_cache(
            tokens,
            names_filter=lambda name: name.endswith("hook_resid_post"),
        )

        logits_by_layer: Dict[int, Tensor] = {}
        for layer_idx in range(self.n_layers):
            hook_name = f"blocks.{layer_idx}.hook_resid_post"
            resid = cache[hook_name]
            logits_by_layer[layer_idx] = self.forward(resid, layer_idx)

        return logits_by_layer
