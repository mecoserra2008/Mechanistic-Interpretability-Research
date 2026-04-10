"""Logit Lens: project intermediate residual stream activations to vocabulary space.

At each layer, the logit lens takes the residual stream, applies the model's
final LayerNorm, then the unembedding matrix to produce a distribution over
tokens. This reveals how the model's "belief" about the next token evolves
across layers without any learned correction.

Reference:
    "Interpreting GPT: The Logit Lens" (nostalgebraist, 2020)
    https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from mech_interp.models.components import LayerNorm, Unembed
from mech_interp.models.hooked_transformer import HookedTransformer


class LogitLens:
    """Project intermediate residual stream activations through the unembedding.

    At each layer, takes the residual stream, applies final LayerNorm, then
    unembedding to get a distribution over tokens. Shows how the model's
    "belief" about the next token evolves across layers.

    Reference: "Interpreting GPT: The Logit Lens" (nostalgebraist, 2020)

    Example:
        model = HookedTransformer.from_pretrained("gpt2")
        lens = LogitLens(model)
        logits_by_layer = lens.run(model, tokens)
        # logits_by_layer[0] has shape (batch, seq, vocab)
    """

    def __init__(self, model: HookedTransformer) -> None:
        """Store reference to model's ln_final and unembed.

        Args:
            model: A HookedTransformer instance whose final LayerNorm
                   and Unembed will be used for projection.
        """
        self.ln_final: LayerNorm = model.ln_final
        self.unembed: Unembed = model.unembed

    @torch.no_grad()
    def run(self, model: HookedTransformer, tokens: Tensor) -> Dict[int, Tensor]:
        """Get prediction distributions at each layer.

        Runs the model with caching enabled, then projects each layer's
        residual stream through ln_final and unembed to obtain logits.

        Args:
            model: The HookedTransformer to run.
            tokens: (batch, seq_len) integer tensor of token IDs.

        Returns:
            Dict mapping layer_idx -> (batch, seq, vocab) logits tensor,
            where each entry contains the logit lens projection at that layer.
        """
        n_layers = model.cfg.n_layers

        # Cache residual stream at each layer's hook_resid_post
        _, cache = model.run_with_cache(
            tokens,
            names_filter=lambda name: name.endswith("hook_resid_post"),
        )

        logits_by_layer: Dict[int, Tensor] = {}
        for layer_idx in range(n_layers):
            hook_name = f"blocks.{layer_idx}.hook_resid_post"
            resid = cache[hook_name]
            # Apply final layer norm and unembed
            normed = self.ln_final(resid)
            logits_by_layer[layer_idx] = self.unembed(normed)

        return logits_by_layer

    @torch.no_grad()
    def get_top_predictions(
        self,
        model: HookedTransformer,
        tokens: Tensor,
        tokenizer,
        k: int = 5,
    ) -> Dict[int, List[List[Tuple[str, float]]]]:
        """Get top-k token predictions at each layer.

        For each layer and each sequence position, returns the top-k most
        probable tokens along with their probabilities.

        Args:
            model: The HookedTransformer to run.
            tokens: (batch, seq_len) integer tensor of token IDs.
            tokenizer: A tokenizer with a ``decode`` method that maps
                       token IDs to strings.
            k: Number of top predictions to return per position.

        Returns:
            Dict mapping layer_idx -> list over sequence positions, where
            each position contains a list of (token_string, probability)
            tuples sorted by descending probability. The outer list
            corresponds to the first batch element.
        """
        logits_by_layer = self.run(model, tokens)
        predictions: Dict[int, List[List[Tuple[str, float]]]] = {}

        for layer_idx, logits in logits_by_layer.items():
            # Use first batch element: (seq_len, vocab)
            probs = F.softmax(logits[0], dim=-1)
            top_probs, top_indices = probs.topk(k, dim=-1)

            layer_predictions: List[List[Tuple[str, float]]] = []
            for pos in range(top_indices.size(0)):
                position_preds: List[Tuple[str, float]] = []
                for j in range(k):
                    token_id = top_indices[pos, j].item()
                    prob = top_probs[pos, j].item()
                    token_str = tokenizer.decode([token_id])
                    position_preds.append((token_str, prob))
                layer_predictions.append(position_preds)
            predictions[layer_idx] = layer_predictions

        return predictions

    @torch.no_grad()
    def get_prediction_trajectory(
        self,
        model: HookedTransformer,
        tokens: Tensor,
        target_pos: int,
        target_token: int,
    ) -> Tensor:
        """Track probability of a specific token across layers.

        Computes the probability assigned to ``target_token`` at sequence
        position ``target_pos`` by the logit lens at every layer, showing
        how confidence in that prediction builds (or fades) through the
        network.

        Args:
            model: The HookedTransformer to run.
            tokens: (batch, seq_len) integer tensor of token IDs.
            target_pos: Sequence position to examine.
            target_token: Token ID whose probability to track.

        Returns:
            (n_layers,) tensor of probabilities for the target token
            at the target position across all layers.
        """
        logits_by_layer = self.run(model, tokens)
        n_layers = len(logits_by_layer)
        trajectory = torch.zeros(n_layers)

        for layer_idx, logits in logits_by_layer.items():
            # Use first batch element at target position
            probs = F.softmax(logits[0, target_pos], dim=-1)
            trajectory[layer_idx] = probs[target_token]

        return trajectory
