"""Transformer model configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TransformerConfig:
    """Configuration for a HookedTransformer model.

    This mirrors the core configuration parameters used in transformer architectures,
    following conventions from TransformerLens and the "A Mathematical Framework for
    Transformer Circuits" paper (Elhage et al., 2021).

    Attributes:
        d_model: Residual stream dimension.
        n_layers: Number of transformer blocks.
        n_heads: Number of attention heads per layer.
        d_head: Dimension of each attention head (default: d_model // n_heads).
        d_mlp: MLP hidden dimension (default: 4 * d_model).
        d_vocab: Vocabulary size.
        n_ctx: Maximum context length (positional embeddings).
        act_fn: Activation function for MLP ("gelu", "relu", "solu").
        eps: LayerNorm epsilon.
        use_attn_scale: Whether to scale attention by 1/sqrt(d_head).
        use_local_attn: Whether to use local (sliding window) attention.
        attn_only: If True, skip MLP layers (attention-only model).
        normalization_type: Type of normalization ("LN" or "LNPre").
        positional_embedding_type: Type of positional embedding ("standard", "rotary").
        model_name: Name identifier for the model.
        tokenizer_name: HuggingFace tokenizer to use (defaults to model_name).
        device: Device to place model on.
    """

    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    d_head: Optional[int] = None
    d_mlp: Optional[int] = None
    d_vocab: int = 50257
    n_ctx: int = 1024
    act_fn: str = "gelu"
    eps: float = 1e-5
    use_attn_scale: bool = True
    use_local_attn: bool = False
    attn_only: bool = False
    normalization_type: str = "LN"
    positional_embedding_type: str = "standard"
    model_name: Optional[str] = None
    tokenizer_name: Optional[str] = None
    device: str = "cpu"

    def __post_init__(self):
        if self.d_head is None:
            self.d_head = self.d_model // self.n_heads
        if self.d_mlp is None:
            self.d_mlp = 4 * self.d_model
        if self.tokenizer_name is None:
            self.tokenizer_name = self.model_name
