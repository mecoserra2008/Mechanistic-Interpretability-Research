"""Transformer components with hook points at every significant activation.

Each component places HookPoints at locations where activations are
interesting for mechanistic interpretability. This follows the approach
from TransformerLens and the "A Mathematical Framework for Transformer
Circuits" paper.

Components:
    Embed       - Token embedding (W_E)
    PosEmbed    - Positional embedding (W_pos)
    Unembed     - Output projection to vocabulary (W_U)
    LayerNorm   - Layer normalization with hook points
    Attention   - Multi-head attention with hooks on Q, K, V, pattern, result
    MLP         - Feed-forward network with hooks on pre/post activations
    TransformerBlock - Full transformer block combining attention + MLP
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange, einsum

from mech_interp.models.hook_points import HookPoint
from mech_interp.models.config import TransformerConfig


class Embed(nn.Module):
    """Token embedding layer: maps token IDs to vectors.

    Provides W_E from the circuits framework.
    """

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.W_E = nn.Parameter(torch.empty(cfg.d_vocab, cfg.d_model))
        nn.init.normal_(self.W_E, std=0.02)

    def forward(self, tokens: Tensor) -> Tensor:
        """Embed token IDs.

        Args:
            tokens: (batch, seq_len) integer tensor.

        Returns:
            (batch, seq_len, d_model) embedding tensor.
        """
        return self.W_E[tokens]


class PosEmbed(nn.Module):
    """Positional embedding layer: adds position information to token embeddings.

    Provides W_pos from the circuits framework.
    """

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.W_pos = nn.Parameter(torch.empty(cfg.n_ctx, cfg.d_model))
        nn.init.normal_(self.W_pos, std=0.02)

    def forward(self, tokens: Tensor) -> Tensor:
        """Get positional embeddings for the given sequence length.

        Args:
            tokens: (batch, seq_len) tensor (used only for shape).

        Returns:
            (1, seq_len, d_model) positional embedding tensor.
        """
        seq_len = tokens.size(1)
        return self.W_pos[:seq_len].unsqueeze(0)


class Unembed(nn.Module):
    """Unembedding layer: projects residual stream to vocabulary logits.

    Provides W_U from the circuits framework.
    """

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.W_U = nn.Parameter(torch.empty(cfg.d_model, cfg.d_vocab))
        self.b_U = nn.Parameter(torch.zeros(cfg.d_vocab))
        nn.init.normal_(self.W_U, std=0.02)

    def forward(self, residual: Tensor) -> Tensor:
        """Project to vocabulary space.

        Args:
            residual: (batch, seq_len, d_model) residual stream tensor.

        Returns:
            (batch, seq_len, d_vocab) logits tensor.
        """
        return residual @ self.W_U + self.b_U


class LayerNorm(nn.Module):
    """Layer normalization with hook points for pre/post normalization.

    Reference:
        Ba et al., "Layer Normalization" (2016).
    """

    def __init__(self, cfg: TransformerConfig, name_prefix: str = "") -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(cfg.d_model))
        self.b = nn.Parameter(torch.zeros(cfg.d_model))
        self.eps = cfg.eps
        self.hook_normalized = HookPoint(name=f"{name_prefix}hook_normalized")

    def forward(self, x: Tensor) -> Tensor:
        """Apply layer normalization.

        Args:
            x: Input tensor of shape (..., d_model).

        Returns:
            Normalized tensor of same shape.
        """
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (x - mean) / torch.sqrt(var + self.eps)
        result = normalized * self.w + self.b
        return self.hook_normalized(result)


class Attention(nn.Module):
    """Multi-head attention with hook points on Q, K, V, attention pattern, and result.

    Provides hooks at every interpretability-relevant activation:
    - hook_q, hook_k, hook_v: Query, key, value projections
    - hook_pattern: Attention weights (after softmax)
    - hook_attn_scores: Attention scores (before softmax)
    - hook_result: Output of attention heads (before output projection)

    Reference:
        "A Mathematical Framework for Transformer Circuits" (Elhage et al., 2021)
        conceptualizes attention as composed of QK and OV circuits.
    """

    def __init__(self, cfg: TransformerConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        prefix = f"blocks.{layer_idx}.attn."

        # Weight matrices: W_Q, W_K, W_V each (d_model, n_heads, d_head)
        self.W_Q = nn.Parameter(torch.empty(cfg.d_model, cfg.n_heads, cfg.d_head))
        self.W_K = nn.Parameter(torch.empty(cfg.d_model, cfg.n_heads, cfg.d_head))
        self.W_V = nn.Parameter(torch.empty(cfg.d_model, cfg.n_heads, cfg.d_head))
        self.W_O = nn.Parameter(torch.empty(cfg.n_heads, cfg.d_head, cfg.d_model))

        self.b_Q = nn.Parameter(torch.zeros(cfg.n_heads, cfg.d_head))
        self.b_K = nn.Parameter(torch.zeros(cfg.n_heads, cfg.d_head))
        self.b_V = nn.Parameter(torch.zeros(cfg.n_heads, cfg.d_head))
        self.b_O = nn.Parameter(torch.zeros(cfg.d_model))

        # Initialize
        for w in [self.W_Q, self.W_K, self.W_V, self.W_O]:
            nn.init.normal_(w, std=0.02)

        # Hook points
        self.hook_q = HookPoint(name=f"{prefix}hook_q")
        self.hook_k = HookPoint(name=f"{prefix}hook_k")
        self.hook_v = HookPoint(name=f"{prefix}hook_v")
        self.hook_attn_scores = HookPoint(name=f"{prefix}hook_attn_scores")
        self.hook_pattern = HookPoint(name=f"{prefix}hook_pattern")
        self.hook_result = HookPoint(name=f"{prefix}hook_result")

        # Attention scale
        self.attn_scale = math.sqrt(cfg.d_head) if cfg.use_attn_scale else 1.0

    def forward(self, x: Tensor) -> Tensor:
        """Compute multi-head attention.

        Args:
            x: (batch, seq_len, d_model) input from residual stream.

        Returns:
            (batch, seq_len, d_model) attention output.
        """
        # Compute Q, K, V: (batch, seq, n_heads, d_head)
        q = einsum(x, self.W_Q, "batch seq d_model, d_model n_heads d_head -> batch seq n_heads d_head") + self.b_Q
        k = einsum(x, self.W_K, "batch seq d_model, d_model n_heads d_head -> batch seq n_heads d_head") + self.b_K
        v = einsum(x, self.W_V, "batch seq d_model, d_model n_heads d_head -> batch seq n_heads d_head") + self.b_V

        q = self.hook_q(q)
        k = self.hook_k(k)
        v = self.hook_v(v)

        # Attention scores: (batch, n_heads, seq_q, seq_k)
        attn_scores = einsum(q, k, "batch seq_q n_heads d_head, batch seq_k n_heads d_head -> batch n_heads seq_q seq_k")
        attn_scores = attn_scores / self.attn_scale
        attn_scores = self.hook_attn_scores(attn_scores)

        # Causal mask
        seq_len = x.size(1)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))

        # Attention pattern (after softmax)
        pattern = F.softmax(attn_scores, dim=-1)
        pattern = self.hook_pattern(pattern)

        # Weighted sum of values: (batch, seq, n_heads, d_head)
        z = einsum(pattern, v, "batch n_heads seq_q seq_k, batch seq_k n_heads d_head -> batch seq_q n_heads d_head")
        z = self.hook_result(z)

        # Output projection: (batch, seq, d_model)
        out = einsum(z, self.W_O, "batch seq n_heads d_head, n_heads d_head d_model -> batch seq d_model") + self.b_O
        return out


class MLP(nn.Module):
    """Feed-forward (MLP) layer with hook points.

    Supports GELU, ReLU, and SoLU activation functions.

    Reference:
        SoLU (Softmax Linear Units) from "Softmax Linear Units"
        (Elhage et al., 2022) - designed to reduce polysemanticity.
    """

    def __init__(self, cfg: TransformerConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        prefix = f"blocks.{layer_idx}.mlp."

        self.W_in = nn.Parameter(torch.empty(cfg.d_model, cfg.d_mlp))
        self.W_out = nn.Parameter(torch.empty(cfg.d_mlp, cfg.d_model))
        self.b_in = nn.Parameter(torch.zeros(cfg.d_mlp))
        self.b_out = nn.Parameter(torch.zeros(cfg.d_model))

        nn.init.normal_(self.W_in, std=0.02)
        nn.init.normal_(self.W_out, std=0.02)

        self.hook_pre = HookPoint(name=f"{prefix}hook_pre")
        self.hook_post = HookPoint(name=f"{prefix}hook_post")

        self.act_fn = self._get_act_fn(cfg.act_fn)

    @staticmethod
    def _get_act_fn(name: str):
        """Get activation function by name."""
        if name == "gelu":
            return F.gelu
        elif name == "relu":
            return F.relu
        elif name == "solu":
            return lambda x: x * F.softmax(x, dim=-1)
        else:
            raise ValueError(f"Unknown activation function: {name}")

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the MLP.

        Args:
            x: (batch, seq_len, d_model) input from residual stream.

        Returns:
            (batch, seq_len, d_model) MLP output.
        """
        pre = x @ self.W_in + self.b_in
        pre = self.hook_pre(pre)
        post = self.act_fn(pre)
        post = self.hook_post(post)
        return post @ self.W_out + self.b_out


class TransformerBlock(nn.Module):
    """A single transformer block: LayerNorm -> Attention -> LayerNorm -> MLP.

    Hook points are placed at residual stream positions:
    - hook_resid_pre: Residual stream before attention
    - hook_resid_mid: Residual stream after attention, before MLP
    - hook_resid_post: Residual stream after MLP
    """

    def __init__(self, cfg: TransformerConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        prefix = f"blocks.{layer_idx}."

        self.ln1 = LayerNorm(cfg, name_prefix=f"{prefix}ln1.")
        self.attn = Attention(cfg, layer_idx)
        self.ln2 = LayerNorm(cfg, name_prefix=f"{prefix}ln2.")
        self.mlp = MLP(cfg, layer_idx) if not cfg.attn_only else None

        self.hook_resid_pre = HookPoint(name=f"{prefix}hook_resid_pre")
        self.hook_resid_mid = HookPoint(name=f"{prefix}hook_resid_mid")
        self.hook_resid_post = HookPoint(name=f"{prefix}hook_resid_post")

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the transformer block.

        Args:
            x: (batch, seq_len, d_model) residual stream.

        Returns:
            (batch, seq_len, d_model) updated residual stream.
        """
        resid_pre = self.hook_resid_pre(x)

        # Attention sublayer
        attn_out = self.attn(self.ln1(resid_pre))
        resid_mid = self.hook_resid_mid(resid_pre + attn_out)

        # MLP sublayer
        if self.mlp is not None:
            mlp_out = self.mlp(self.ln2(resid_mid))
            resid_post = self.hook_resid_post(resid_mid + mlp_out)
        else:
            resid_post = self.hook_resid_post(resid_mid)

        return resid_post
