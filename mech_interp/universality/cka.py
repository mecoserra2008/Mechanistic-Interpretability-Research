"""Centered Kernel Alignment (CKA) for comparing neural representations.

CKA is a representation similarity metric that is invariant to orthogonal
transformations and isotropic scaling, making it well-suited for comparing
learned representations across different model instances. Unlike naive
cosine similarity of weight matrices, CKA compares the *structure* of
representations rather than individual neuron activations.

Linear CKA uses a linear kernel and is equivalent to comparing the
uncentered covariance structure. Kernel CKA uses an RBF kernel for
capturing nonlinear relationships.

Open hypothesis being tested:
    CKA scores increase with model scale, supporting the Platonic
    Representation Hypothesis. We also test whether CKA is highest
    for features learned at the same layer depth (relative) vs absolute
    layer position.

Reference:
    Kornblith et al., "Similarity of Neural Network Representations
    Revisited" (ICML 2019) - https://arxiv.org/abs/1905.00414
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor


@dataclass
class CKAResult:
    """Result of a CKA comparison between two representation sets.

    Attributes:
        score: CKA similarity score in [0, 1]. Higher means more similar.
        hsic_xy: HSIC(X, Y) - the cross-similarity statistic.
        hsic_xx: HSIC(X, X) - self-similarity of X.
        hsic_yy: HSIC(Y, Y) - self-similarity of Y.
    """

    score: float
    hsic_xy: float
    hsic_xx: float
    hsic_yy: float


def _centering_matrix(n: int, device: torch.device) -> Tensor:
    """Compute the centering matrix H = I - (1/n) * 11^T.

    Args:
        n: Dimension of the matrix.
        device: Torch device.

    Returns:
        (n, n) centering matrix.
    """
    return torch.eye(n, device=device) - torch.ones(n, n, device=device) / n


def _hsic(K: Tensor, L: Tensor) -> Tensor:
    """Compute the empirical Hilbert-Schmidt Independence Criterion.

    HSIC(K, L) = (1 / (n-1)^2) * trace(K @ H @ L @ H)

    Args:
        K: (n, n) kernel matrix for first representation.
        L: (n, n) kernel matrix for second representation.

    Returns:
        Scalar HSIC value.
    """
    n = K.size(0)
    H = _centering_matrix(n, K.device)
    KH = K @ H
    LH = L @ H
    return (KH * LH.T).sum() / ((n - 1) ** 2)


def linear_cka(X: Tensor, Y: Tensor) -> CKAResult:
    """Compute linear CKA between two sets of representations.

    Linear CKA uses linear kernels K = X @ X^T and L = Y @ Y^T.
    This is computationally efficient and captures the covariance
    structure of the representations.

    Args:
        X: (n_samples, d_x) representations from model/layer 1.
        Y: (n_samples, d_y) representations from model/layer 2.

    Returns:
        CKAResult with the similarity score and HSIC components.
    """
    assert X.size(0) == Y.size(0), "Must have same number of samples"

    # Center the representations
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)

    # Linear kernels
    K = X @ X.T
    L = Y @ Y.T

    hsic_xy = _hsic(K, L)
    hsic_xx = _hsic(K, K)
    hsic_yy = _hsic(L, L)

    denom = torch.sqrt(hsic_xx * hsic_yy).clamp(min=1e-10)
    score = (hsic_xy / denom).item()

    return CKAResult(
        score=score,
        hsic_xy=hsic_xy.item(),
        hsic_xx=hsic_xx.item(),
        hsic_yy=hsic_yy.item(),
    )


def kernel_cka(
    X: Tensor,
    Y: Tensor,
    sigma: Optional[float] = None,
) -> CKAResult:
    """Compute kernel CKA using RBF (Gaussian) kernels.

    Kernel CKA captures nonlinear representational similarity. The RBF
    kernel width can be set manually or estimated from the data median
    pairwise distance (median heuristic).

    Args:
        X: (n_samples, d_x) representations from model/layer 1.
        Y: (n_samples, d_y) representations from model/layer 2.
        sigma: RBF kernel bandwidth. If None, uses the median heuristic.

    Returns:
        CKAResult with the similarity score and HSIC components.
    """
    assert X.size(0) == Y.size(0), "Must have same number of samples"

    def _rbf_kernel(Z: Tensor, sigma_val: float) -> Tensor:
        """Compute RBF kernel matrix."""
        dists = torch.cdist(Z, Z, p=2).pow(2)
        return torch.exp(-dists / (2 * sigma_val ** 2))

    def _estimate_sigma(Z: Tensor) -> float:
        """Estimate kernel bandwidth using median heuristic."""
        dists = torch.cdist(Z, Z, p=2)
        # Use median of non-zero distances
        mask = ~torch.eye(Z.size(0), dtype=torch.bool, device=Z.device)
        median_dist = dists[mask].median().item()
        return max(median_dist, 1e-5)

    sigma_x = sigma if sigma is not None else _estimate_sigma(X)
    sigma_y = sigma if sigma is not None else _estimate_sigma(Y)

    K = _rbf_kernel(X, sigma_x)
    L = _rbf_kernel(Y, sigma_y)

    hsic_xy = _hsic(K, L)
    hsic_xx = _hsic(K, K)
    hsic_yy = _hsic(L, L)

    denom = torch.sqrt(hsic_xx * hsic_yy).clamp(min=1e-10)
    score = (hsic_xy / denom).item()

    return CKAResult(
        score=score,
        hsic_xy=hsic_xy.item(),
        hsic_xx=hsic_xx.item(),
        hsic_yy=hsic_yy.item(),
    )


class CKA:
    """Layerwise CKA comparison between two models.

    Computes CKA similarity between every pair of layers from two models,
    producing a similarity matrix that reveals structural correspondence
    in learned representations.

    This is the key tool for testing the Platonic Representation Hypothesis:
    if models converge on similar representations, the CKA matrix should show
    a strong diagonal (corresponding layers are most similar) or a consistent
    block structure.

    Args:
        kernel: Kernel type to use ("linear" or "rbf").
        sigma: RBF bandwidth (only used when kernel="rbf").
    """

    def __init__(
        self,
        kernel: str = "linear",
        sigma: Optional[float] = None,
    ) -> None:
        self.kernel = kernel
        self.sigma = sigma

    @torch.no_grad()
    def compare_layers(
        self,
        activations_a: Dict[str, Tensor],
        activations_b: Dict[str, Tensor],
    ) -> Dict[Tuple[str, str], float]:
        """Compare all layer pairs between two models using CKA.

        Args:
            activations_a: Dict mapping layer name to (n_samples, d) activations
                from model A.
            activations_b: Dict mapping layer name to (n_samples, d) activations
                from model B.

        Returns:
            Dict mapping (layer_a, layer_b) pairs to CKA similarity scores.
        """
        results = {}
        for name_a, acts_a in activations_a.items():
            for name_b, acts_b in activations_b.items():
                if acts_a.dim() == 3:
                    acts_a = acts_a.reshape(-1, acts_a.size(-1))
                if acts_b.dim() == 3:
                    acts_b = acts_b.reshape(-1, acts_b.size(-1))

                # Subsample if too many samples (CKA scales as O(n^2))
                n = min(acts_a.size(0), acts_b.size(0), 2000)
                acts_a_sub = acts_a[:n]
                acts_b_sub = acts_b[:n]

                if self.kernel == "rbf":
                    result = kernel_cka(acts_a_sub, acts_b_sub, self.sigma)
                else:
                    result = linear_cka(acts_a_sub, acts_b_sub)

                results[(name_a, name_b)] = result.score

        return results

    @torch.no_grad()
    def similarity_matrix(
        self,
        activations_a: Dict[str, Tensor],
        activations_b: Dict[str, Tensor],
    ) -> Tuple[Tensor, List[str], List[str]]:
        """Compute a full CKA similarity matrix between two models.

        Args:
            activations_a: Ordered dict of layer activations from model A.
            activations_b: Ordered dict of layer activations from model B.

        Returns:
            Tuple of:
                - (n_layers_a, n_layers_b) similarity matrix
                - List of layer names from model A
                - List of layer names from model B
        """
        names_a = list(activations_a.keys())
        names_b = list(activations_b.keys())
        scores = self.compare_layers(activations_a, activations_b)

        matrix = torch.zeros(len(names_a), len(names_b))
        for i, na in enumerate(names_a):
            for j, nb in enumerate(names_b):
                matrix[i, j] = scores.get((na, nb), 0.0)

        return matrix, names_a, names_b
