"""Common metrics for mechanistic interpretability analysis."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def cross_entropy_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Compute cross-entropy loss.

    Args:
        logits: Model logits of shape (batch, seq_len, vocab_size) or (batch, vocab_size).
        targets: Target token IDs of shape (batch, seq_len) or (batch,).

    Returns:
        Scalar cross-entropy loss.
    """
    if logits.dim() == 3:
        # (batch, seq_len, vocab) -> (batch * seq_len, vocab)
        logits = logits.reshape(-1, logits.size(-1))
        targets = targets.reshape(-1)
    return F.cross_entropy(logits, targets)


def kl_divergence(
    logits_p: Tensor,
    logits_q: Tensor,
    log_target: bool = False,
) -> Tensor:
    """Compute KL divergence between two sets of logits.

    KL(P || Q) where P is the target distribution and Q is the approximation.

    Args:
        logits_p: Logits for distribution P (target).
        logits_q: Logits for distribution Q (approximation).
        log_target: Whether logits_p are already log-probabilities.

    Returns:
        Scalar KL divergence.
    """
    log_p = F.log_softmax(logits_p, dim=-1)
    log_q = F.log_softmax(logits_q, dim=-1)
    return F.kl_div(log_q, log_p, log_target=True, reduction="batchmean")


def l0_norm(tensor: Tensor, threshold: float = 0.0) -> Tensor:
    """Compute L0 norm (number of non-zero elements).

    Args:
        tensor: Input tensor.
        threshold: Values with absolute value below this are treated as zero.

    Returns:
        Mean L0 norm across the batch dimension.
    """
    if tensor.dim() >= 2:
        return (tensor.abs() > threshold).float().sum(dim=-1).mean()
    return (tensor.abs() > threshold).float().sum()


def l1_norm(tensor: Tensor) -> Tensor:
    """Compute mean L1 norm across the batch."""
    if tensor.dim() >= 2:
        return tensor.abs().sum(dim=-1).mean()
    return tensor.abs().sum()


def cosine_similarity(a: Tensor, b: Tensor, dim: int = -1) -> Tensor:
    """Compute cosine similarity between two tensors.

    Args:
        a: First tensor.
        b: Second tensor.
        dim: Dimension along which to compute similarity.

    Returns:
        Cosine similarity values.
    """
    return F.cosine_similarity(a, b, dim=dim)


def explained_variance(original: Tensor, reconstructed: Tensor) -> Tensor:
    """Compute fraction of variance explained by the reconstruction.

    Args:
        original: Original activations.
        reconstructed: Reconstructed activations.

    Returns:
        Scalar explained variance ratio (1.0 = perfect reconstruction).
    """
    residual_var = (original - reconstructed).var()
    total_var = original.var()
    return 1.0 - residual_var / (total_var + 1e-8)


def loss_recovered(
    original_loss: Tensor,
    reconstructed_loss: Tensor,
    zero_ablation_loss: Tensor,
) -> Tensor:
    """Compute the fraction of CE loss recovered by SAE reconstruction.

    loss_recovered = (zero_ablation_loss - reconstructed_loss) /
                     (zero_ablation_loss - original_loss)

    A value of 1.0 means perfect reconstruction; 0.0 means no better than ablation.

    Args:
        original_loss: CE loss with the original model.
        reconstructed_loss: CE loss with SAE-reconstructed activations.
        zero_ablation_loss: CE loss with activations zeroed out.

    Returns:
        Scalar loss recovered fraction.
    """
    denominator = zero_ablation_loss - original_loss
    return (zero_ablation_loss - reconstructed_loss) / (denominator + 1e-8)
