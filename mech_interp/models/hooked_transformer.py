"""HookedTransformer: A transformer model with full activation access.

The HookedTransformer wraps a standard GPT-style transformer architecture
with HookPoints at every significant activation, enabling caching, inspection,
and modification of internal states during the forward pass.

This is the core model class for mechanistic interpretability research,
inspired by TransformerLens (Nanda, 2022).

Key capabilities:
    - run_with_cache(): Forward pass that caches all activations
    - run_with_hooks(): Forward pass with custom hook functions
    - from_pretrained(): Load pretrained weights from HuggingFace

Reference:
    Neel Nanda, "TransformerLens" (2022)
    https://github.com/TransformerLensOrg/TransformerLens
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.models.config import TransformerConfig
from mech_interp.models.hook_points import HookPoint, HookFunction
from mech_interp.models.components import (
    Embed,
    PosEmbed,
    Unembed,
    LayerNorm,
    TransformerBlock,
)
from mech_interp.utils.activations import ActivationCache


class HookedTransformer(nn.Module):
    """Transformer model with hook points for mechanistic interpretability.

    Architecture:
        tokens -> Embed + PosEmbed -> [TransformerBlock x N] -> LayerNorm -> Unembed -> logits

    Each TransformerBlock contains:
        hook_resid_pre -> LN1 -> Attention(hook_q, hook_k, hook_v, hook_pattern, hook_result) ->
        hook_resid_mid -> LN2 -> MLP(hook_pre, hook_post) -> hook_resid_post

    Example:
        cfg = TransformerConfig(d_model=256, n_layers=4, n_heads=4, d_vocab=1000)
        model = HookedTransformer(cfg)

        # Cache all activations
        logits, cache = model.run_with_cache(tokens)
        attn_patterns = cache["blocks.0.attn.hook_pattern"]

        # Run with custom hooks
        def double_attn(tensor, hook):
            return tensor * 2.0
        logits = model.run_with_hooks(tokens, fwd_hooks=[("blocks.0.attn.hook_pattern", double_attn)])
    """

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Embedding layers
        self.embed = Embed(cfg)
        self.pos_embed = PosEmbed(cfg)
        self.hook_embed = HookPoint(name="hook_embed")
        self.hook_pos_embed = HookPoint(name="hook_pos_embed")

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg, layer_idx=i) for i in range(cfg.n_layers)
        ])

        # Output layers
        self.ln_final = LayerNorm(cfg, name_prefix="ln_final.")
        self.unembed = Unembed(cfg)

        self.to(cfg.device)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def all_hook_points(self) -> Dict[str, HookPoint]:
        """Return all HookPoint modules in the model, keyed by name."""
        hooks = {}
        for name, module in self.named_modules():
            if isinstance(module, HookPoint):
                hooks[module.name] = module
        return hooks

    def hook_point_names(self) -> List[str]:
        """Return sorted list of all hook point names."""
        return sorted(self.all_hook_points().keys())

    def forward(self, tokens: Tensor) -> Tensor:
        """Standard forward pass returning logits.

        Args:
            tokens: (batch, seq_len) integer tensor of token IDs.

        Returns:
            (batch, seq_len, d_vocab) logits tensor.
        """
        # Embedding
        embed = self.hook_embed(self.embed(tokens))
        pos_embed = self.hook_pos_embed(self.pos_embed(tokens))
        residual = embed + pos_embed

        # Transformer blocks
        for block in self.blocks:
            residual = block(residual)

        # Output
        residual = self.ln_final(residual)
        logits = self.unembed(residual)
        return logits

    def run_with_cache(
        self,
        tokens: Tensor,
        names_filter: Optional[Callable[[str], bool]] = None,
    ) -> Tuple[Tensor, ActivationCache]:
        """Forward pass that caches activations at all hook points.

        Args:
            tokens: (batch, seq_len) integer tensor of token IDs.
            names_filter: Optional filter function. Only hook points whose names
                          pass this filter will be cached. If None, all are cached.

        Returns:
            Tuple of (logits, cache) where cache is an ActivationCache
            containing all (or filtered) intermediate activations.
        """
        cache = ActivationCache()

        def make_cache_hook(hook_name: str) -> HookFunction:
            def cache_hook(tensor: Tensor, hook_point: HookPoint) -> None:
                cache[hook_name] = tensor.detach().clone()
            return cache_hook

        # Register cache hooks
        hook_points = self.all_hook_points()
        for name, hp in hook_points.items():
            if names_filter is None or names_filter(name):
                hp.add_hook(make_cache_hook(name))

        try:
            logits = self.forward(tokens)
        finally:
            # Always clean up hooks
            for hp in hook_points.values():
                hp.remove_hooks()

        return logits, cache

    def run_with_hooks(
        self,
        tokens: Tensor,
        fwd_hooks: Optional[List[Tuple[str, HookFunction]]] = None,
        bwd_hooks: Optional[List[Tuple[str, HookFunction]]] = None,
    ) -> Tensor:
        """Forward pass with user-supplied hooks.

        Args:
            tokens: (batch, seq_len) integer tensor of token IDs.
            fwd_hooks: List of (hook_name, hook_fn) tuples for forward hooks.
            bwd_hooks: List of (hook_name, hook_fn) tuples for backward hooks.

        Returns:
            (batch, seq_len, d_vocab) logits tensor.
        """
        fwd_hooks = fwd_hooks or []
        bwd_hooks = bwd_hooks or []

        hook_points = self.all_hook_points()

        # Register forward hooks
        for name, fn in fwd_hooks:
            if name in hook_points:
                hook_points[name].add_hook(fn, direction="fwd")

        # Register backward hooks
        for name, fn in bwd_hooks:
            if name in hook_points:
                hook_points[name].add_hook(fn, direction="bwd")

        try:
            logits = self.forward(tokens)
        finally:
            # Always clean up hooks
            for hp in hook_points.values():
                hp.remove_hooks()

        return logits

    def get_residual_stream(
        self,
        tokens: Tensor,
        layer: int,
        include_mlp: bool = True,
    ) -> Tensor:
        """Get the residual stream at a specific layer.

        Args:
            tokens: (batch, seq_len) integer tensor.
            layer: Layer index.
            include_mlp: If True, return residual after MLP. If False, after attention only.

        Returns:
            (batch, seq_len, d_model) residual stream tensor.
        """
        position = "post" if include_mlp else "mid"
        hook_name = f"blocks.{layer}.hook_resid_{position}"

        _, cache = self.run_with_cache(tokens, names_filter=lambda n: n == hook_name)
        return cache[hook_name]

    @classmethod
    def from_config(cls, cfg: TransformerConfig) -> "HookedTransformer":
        """Create a new model from a configuration (random weights).

        Args:
            cfg: Model configuration.

        Returns:
            New HookedTransformer instance.
        """
        return cls(cfg)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        device: str = "cpu",
    ) -> "HookedTransformer":
        """Load a pretrained model and wrap it with hook points.

        Supports loading GPT-2 family models from HuggingFace and mapping
        their weights to our hook-compatible architecture.

        Args:
            model_name: HuggingFace model identifier (e.g., "gpt2", "gpt2-medium").
            device: Device to place the model on.

        Returns:
            HookedTransformer with pretrained weights.
        """
        from transformers import AutoConfig, AutoModelForCausalLM

        hf_config = AutoConfig.from_pretrained(model_name)
        hf_model = AutoModelForCausalLM.from_pretrained(model_name)

        # Map HuggingFace config to our config
        cfg = TransformerConfig(
            d_model=hf_config.n_embd,
            n_layers=hf_config.n_layer,
            n_heads=hf_config.n_head,
            d_vocab=hf_config.vocab_size,
            n_ctx=hf_config.n_positions,
            model_name=model_name,
            device=device,
        )

        model = cls(cfg)
        model._load_gpt2_weights(hf_model)
        model.to(device)
        return model

    def _load_gpt2_weights(self, hf_model) -> None:
        """Load weights from a HuggingFace GPT-2 model.

        Maps from HuggingFace's naming convention to our architecture.
        """
        sd = hf_model.state_dict()

        # Token embedding
        self.embed.W_E.data = sd["transformer.wte.weight"].clone()

        # Positional embedding
        self.pos_embed.W_pos.data = sd["transformer.wpe.weight"].clone()

        # Transformer blocks
        for i in range(self.cfg.n_layers):
            prefix = f"transformer.h.{i}."
            block = self.blocks[i]

            # Layer norms
            block.ln1.w.data = sd[f"{prefix}ln_1.weight"].clone()
            block.ln1.b.data = sd[f"{prefix}ln_1.bias"].clone()
            block.ln2.w.data = sd[f"{prefix}ln_2.weight"].clone()
            block.ln2.b.data = sd[f"{prefix}ln_2.bias"].clone()

            # Attention weights - GPT-2 stores QKV as a single fused matrix
            qkv_weight = sd[f"{prefix}attn.c_attn.weight"].clone()  # (d_model, 3*d_model)
            qkv_bias = sd[f"{prefix}attn.c_attn.bias"].clone()  # (3*d_model,)

            d_model = self.cfg.d_model
            n_heads = self.cfg.n_heads
            d_head = self.cfg.d_head

            # Split into Q, K, V and reshape to (d_model, n_heads, d_head)
            q_w, k_w, v_w = qkv_weight.split(d_model, dim=1)
            block.attn.W_Q.data = q_w.reshape(d_model, n_heads, d_head)
            block.attn.W_K.data = k_w.reshape(d_model, n_heads, d_head)
            block.attn.W_V.data = v_w.reshape(d_model, n_heads, d_head)

            q_b, k_b, v_b = qkv_bias.split(d_model)
            block.attn.b_Q.data = q_b.reshape(n_heads, d_head)
            block.attn.b_K.data = k_b.reshape(n_heads, d_head)
            block.attn.b_V.data = v_b.reshape(n_heads, d_head)

            # Output projection
            o_weight = sd[f"{prefix}attn.c_proj.weight"].clone()  # (d_model, d_model)
            block.attn.W_O.data = o_weight.reshape(d_model, n_heads, d_head).permute(1, 2, 0)
            block.attn.b_O.data = sd[f"{prefix}attn.c_proj.bias"].clone()

            # MLP weights
            if block.mlp is not None:
                block.mlp.W_in.data = sd[f"{prefix}mlp.c_fc.weight"].clone()
                block.mlp.b_in.data = sd[f"{prefix}mlp.c_fc.bias"].clone()
                block.mlp.W_out.data = sd[f"{prefix}mlp.c_proj.weight"].clone()
                block.mlp.b_out.data = sd[f"{prefix}mlp.c_proj.bias"].clone()

        # Final layer norm
        self.ln_final.w.data = sd["transformer.ln_f.weight"].clone()
        self.ln_final.b.data = sd["transformer.ln_f.bias"].clone()

        # Unembedding (tied with embedding in GPT-2)
        self.unembed.W_U.data = sd["transformer.wte.weight"].clone().T
        self.unembed.b_U.data.zero_()
