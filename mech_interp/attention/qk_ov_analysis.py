"""QK and OV circuit analysis.

Decomposes attention heads into their QK circuit (what to attend to) and
OV circuit (what information to move), following the mathematical framework
for transformer circuits.

The QK circuit determines attention patterns: W_Q^T @ W_K
The OV circuit determines value mapping: W_O @ W_V

Reference:
    "A Mathematical Framework for Transformer Circuits" (Elhage et al., 2021)
    https://transformer-circuits.pub/2021/framework/index.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass
class QKAnalysis:
    """Results of QK circuit analysis for an attention head."""
    layer: int
    head: int
    W_QK: Tensor  # (d_model, d_model) - full QK matrix
    eigenvalues: Tensor  # Top eigenvalues (shows principal attending directions)
    eigenvectors: Tensor  # Corresponding eigenvectors
    positional_component: Optional[Tensor] = None  # QK applied to positional embeddings


@dataclass
class OVAnalysis:
    """Results of OV circuit analysis for an attention head."""
    layer: int
    head: int
    W_OV: Tensor  # (d_model, d_model) - full OV matrix
    eigenvalues: Tensor  # Top eigenvalues
    eigenvectors: Tensor  # Corresponding eigenvectors
    copying_score: float = 0.0  # How much the OV circuit copies vs transforms


def analyze_qk_circuit(
    model,
    layer: int,
    head: int,
    n_eigenvalues: int = 10,
) -> QKAnalysis:
    """Analyze the QK circuit of an attention head.

    The QK circuit W_Q^T @ W_K determines what the head attends to.
    Its eigendecomposition reveals the principal directions that drive
    attention patterns.

    Args:
        model: HookedTransformer model.
        layer: Layer index.
        head: Head index.
        n_eigenvalues: Number of top eigenvalues to compute.

    Returns:
        QKAnalysis with the full QK matrix and its spectral decomposition.
    """
    block = model.blocks[layer]

    W_Q = block.attn.W_Q[:, head, :]  # (d_model, d_head)
    W_K = block.attn.W_K[:, head, :]  # (d_model, d_head)

    # Full QK matrix: (d_model, d_model)
    W_QK = W_Q @ W_K.T

    # Eigendecomposition for analysis
    eigenvalues, eigenvectors = torch.linalg.eigh(W_QK.float())
    # Sort by magnitude (descending)
    sorted_idx = eigenvalues.abs().argsort(descending=True)
    top_eigenvalues = eigenvalues[sorted_idx[:n_eigenvalues]]
    top_eigenvectors = eigenvectors[:, sorted_idx[:n_eigenvalues]]

    # Positional component: W_pos^T @ W_QK @ W_pos
    pos_component = None
    if hasattr(model, "pos_embed"):
        W_pos = model.pos_embed.W_pos  # (n_ctx, d_model)
        pos_component = W_pos @ W_QK @ W_pos.T  # (n_ctx, n_ctx)

    return QKAnalysis(
        layer=layer,
        head=head,
        W_QK=W_QK.detach(),
        eigenvalues=top_eigenvalues.detach(),
        eigenvectors=top_eigenvectors.detach(),
        positional_component=pos_component.detach() if pos_component is not None else None,
    )


def analyze_ov_circuit(
    model,
    layer: int,
    head: int,
    n_eigenvalues: int = 10,
) -> OVAnalysis:
    """Analyze the OV circuit of an attention head.

    The OV circuit W_V @ W_O determines what information the head moves
    from attended-to positions to the current position.

    If the OV circuit is approximately the identity (high copying score),
    the head copies token information. If it's low-rank, it projects
    information into specific subspaces.

    Args:
        model: HookedTransformer model.
        layer: Layer index.
        head: Head index.
        n_eigenvalues: Number of top eigenvalues to compute.

    Returns:
        OVAnalysis with the full OV matrix and its spectral decomposition.
    """
    block = model.blocks[layer]

    W_V = block.attn.W_V[:, head, :]  # (d_model, d_head)
    W_O = block.attn.W_O[head, :, :]  # (d_head, d_model)

    # Full OV matrix: (d_model, d_model)
    W_OV = W_V @ W_O

    # Eigendecomposition
    eigenvalues, eigenvectors = torch.linalg.eigh(W_OV.float())
    sorted_idx = eigenvalues.abs().argsort(descending=True)
    top_eigenvalues = eigenvalues[sorted_idx[:n_eigenvalues]]
    top_eigenvectors = eigenvectors[:, sorted_idx[:n_eigenvalues]]

    # Copying score: how close is W_OV to identity?
    d_model = W_OV.size(0)
    identity = torch.eye(d_model, device=W_OV.device)
    copying_score = 1.0 - (W_OV - identity).norm().item() / identity.norm().item()

    return OVAnalysis(
        layer=layer,
        head=head,
        W_OV=W_OV.detach(),
        eigenvalues=top_eigenvalues.detach(),
        eigenvectors=top_eigenvectors.detach(),
        copying_score=copying_score,
    )


def compute_full_ov_circuit(
    model,
    layer: int,
    head: int,
) -> Tensor:
    """Compute the full OV circuit through embedding and unembedding.

    This gives W_E @ W_V @ W_O @ W_U, which shows how the head maps
    input tokens to output tokens via the value-output path.

    Args:
        model: HookedTransformer model.
        layer: Layer index.
        head: Head index.

    Returns:
        (d_vocab, d_vocab) matrix showing token-to-token mapping.
    """
    W_V = model.blocks[layer].attn.W_V[:, head, :]  # (d_model, d_head)
    W_O = model.blocks[layer].attn.W_O[head, :, :]  # (d_head, d_model)
    W_E = model.embed.W_E  # (d_vocab, d_model)
    W_U = model.unembed.W_U  # (d_model, d_vocab)

    return W_E @ W_V @ W_O @ W_U  # (d_vocab, d_vocab)
