"""SAE feature absorption and splitting detection.

Feature absorption occurs when one SAE feature gradually subsumes the
function of another during training, causing the absorbed feature to
become less active or die entirely. Feature splitting occurs when a
single concept fractures across many features in the dictionary.

Both phenomena compromise the interpretability of SAE features:
- Absorption creates features that look monosemantic but actually
  carry hidden information from absorbed features
- Splitting makes it impossible to study a concept by examining a
  single feature - you must track a constellation of features

Open hypotheses tested:
    1. Absorption rate increases with dictionary size (d_sae)
    2. Absorbed features are more likely to be polysemantic
    3. Split features have correlated activation patterns
    4. JumpReLU SAEs have lower absorption rates than standard SAEs
       due to their learnable thresholds

Reference:
    "Scaling Monosemanticity" (Anthropic, 2024) - Feature splitting
    observations and the absorption phenomenon.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Union

import logging

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.sae.standard_sae import StandardSAE
from mech_interp.sae.topk_sae import TopKSAE
from mech_interp.sae.jumprelu_sae import JumpReLUSAE

logger = logging.getLogger(__name__)

SAEModel = Union[StandardSAE, TopKSAE, JumpReLUSAE]


@dataclass
class AbsorptionCandidate:
    """A candidate pair where one feature may have absorbed another.

    Attributes:
        absorber_idx: Index of the feature doing the absorbing.
        absorbed_idx: Index of the feature being absorbed.
        weight_similarity: Cosine similarity between decoder weights.
        activation_overlap: Fraction of inputs where both features fire.
        absorption_score: Composite score (higher = more likely absorbed).
        absorber_firing_rate: How often the absorber fires.
        absorbed_firing_rate: How often the absorbed feature fires.
    """

    absorber_idx: int
    absorbed_idx: int
    weight_similarity: float
    activation_overlap: float
    absorption_score: float
    absorber_firing_rate: float
    absorbed_firing_rate: float


@dataclass
class SplitCluster:
    """A cluster of features that may represent a split concept.

    Attributes:
        feature_indices: Indices of features in this cluster.
        mean_pairwise_similarity: Average cosine similarity within cluster.
        joint_firing_rate: How often at least one cluster feature fires.
        individual_firing_rates: Per-feature firing rates.
        reconstruction_improvement: How much better the cluster reconstructs
            vs the best single feature.
    """

    feature_indices: List[int]
    mean_pairwise_similarity: float
    joint_firing_rate: float
    individual_firing_rates: List[float]
    reconstruction_improvement: float


@dataclass
class AbsorptionReport:
    """Complete report on feature absorption and splitting.

    Attributes:
        absorption_candidates: Pairs where absorption may have occurred.
        split_clusters: Groups of features that may be splits.
        n_dead_features: Number of features that never fire.
        n_rare_features: Number of features with very low firing rates.
        absorption_rate: Fraction of features potentially absorbed.
        splitting_rate: Fraction of features potentially split.
    """

    absorption_candidates: List[AbsorptionCandidate]
    split_clusters: List[SplitCluster]
    n_dead_features: int
    n_rare_features: int
    absorption_rate: float
    splitting_rate: float


class AbsorptionDetector:
    """Detect feature absorption and splitting in trained SAEs.

    Feature absorption and splitting are key failure modes of sparse
    autoencoders that compromise their interpretability. This detector
    identifies:

    1. **Absorption**: Feature pairs where one has high decoder weight
       similarity to another but much lower firing rate, suggesting it
       has been absorbed.

    2. **Splitting**: Clusters of features with similar decoder weights
       and correlated activation patterns, suggesting a single concept
       has been fragmented.

    Args:
        sae: Trained sparse autoencoder to analyze.
        similarity_threshold: Minimum cosine similarity for absorption/split
            candidates.
        firing_rate_ratio: Minimum ratio of absorber/absorbed firing rates
            for absorption candidates.
    """

    def __init__(
        self,
        sae: SAEModel,
        similarity_threshold: float = 0.7,
        firing_rate_ratio: float = 5.0,
    ) -> None:
        self.sae = sae
        self.sae.eval()
        self.similarity_threshold = similarity_threshold
        self.firing_rate_ratio = firing_rate_ratio

    @torch.no_grad()
    def detect(
        self,
        activations: Tensor,
        dead_threshold: float = 1e-5,
        rare_threshold: float = 0.01,
    ) -> AbsorptionReport:
        """Run full absorption and splitting analysis.

        Args:
            activations: (n_samples, d_model) model activations to analyze.
            dead_threshold: Firing rate below this is considered dead.
            rare_threshold: Firing rate below this is considered rare.

        Returns:
            AbsorptionReport with all detected issues.
        """
        if activations.dim() == 3:
            activations = activations.reshape(-1, activations.size(-1))

        logger.info("Running absorption detection on %d samples", activations.size(0))

        # Encode all activations
        features = self.sae.encode(activations)
        d_sae = features.size(-1)

        # Compute firing rates
        firing_rates = (features > 0).float().mean(dim=0)

        # Get decoder weights
        decoder_weights = self._get_decoder_weights()

        # Detect dead and rare features
        n_dead = (firing_rates < dead_threshold).sum().item()
        n_rare = ((firing_rates >= dead_threshold) & (firing_rates < rare_threshold)).sum().item()

        # Detect absorption
        absorption_candidates = self._detect_absorption(
            decoder_weights, features, firing_rates
        )

        # Detect splitting
        split_clusters = self._detect_splitting(
            decoder_weights, features, firing_rates, activations
        )

        # Compute rates
        n_absorbed = len(set(c.absorbed_idx for c in absorption_candidates))
        n_split = len(set(
            idx for cluster in split_clusters for idx in cluster.feature_indices
        ))

        return AbsorptionReport(
            absorption_candidates=absorption_candidates,
            split_clusters=split_clusters,
            n_dead_features=int(n_dead),
            n_rare_features=int(n_rare),
            absorption_rate=n_absorbed / max(d_sae, 1),
            splitting_rate=n_split / max(d_sae, 1),
        )

    def _detect_absorption(
        self,
        decoder_weights: Tensor,
        features: Tensor,
        firing_rates: Tensor,
    ) -> List[AbsorptionCandidate]:
        """Detect feature pairs where absorption may have occurred.

        Absorption signature: two features with similar decoder weights
        but very different firing rates. The higher-firing feature has
        absorbed the function of the lower-firing one.

        Args:
            decoder_weights: (d_sae, d_model) decoder weight matrix.
            features: (n_samples, d_sae) encoded feature activations.
            firing_rates: (d_sae,) per-feature firing rates.

        Returns:
            List of AbsorptionCandidate pairs.
        """
        # Compute pairwise cosine similarity of decoder weights
        W_normed = decoder_weights / (decoder_weights.norm(dim=1, keepdim=True) + 1e-8)
        sim_matrix = W_normed @ W_normed.T

        candidates = []
        d_sae = decoder_weights.size(0)

        for i in range(d_sae):
            for j in range(i + 1, d_sae):
                sim = sim_matrix[i, j].item()
                if sim < self.similarity_threshold:
                    continue

                fr_i = firing_rates[i].item()
                fr_j = firing_rates[j].item()

                # Determine which is the absorber (higher firing rate)
                if fr_i > fr_j and fr_j > 0:
                    ratio = fr_i / (fr_j + 1e-10)
                    if ratio >= self.firing_rate_ratio:
                        overlap = self._compute_overlap(features, i, j)
                        score = sim * (1 - fr_j / (fr_i + 1e-10))
                        candidates.append(AbsorptionCandidate(
                            absorber_idx=i,
                            absorbed_idx=j,
                            weight_similarity=sim,
                            activation_overlap=overlap,
                            absorption_score=score,
                            absorber_firing_rate=fr_i,
                            absorbed_firing_rate=fr_j,
                        ))
                elif fr_j > fr_i and fr_i > 0:
                    ratio = fr_j / (fr_i + 1e-10)
                    if ratio >= self.firing_rate_ratio:
                        overlap = self._compute_overlap(features, j, i)
                        score = sim * (1 - fr_i / (fr_j + 1e-10))
                        candidates.append(AbsorptionCandidate(
                            absorber_idx=j,
                            absorbed_idx=i,
                            weight_similarity=sim,
                            activation_overlap=overlap,
                            absorption_score=score,
                            absorber_firing_rate=fr_j,
                            absorbed_firing_rate=fr_i,
                        ))

        # Sort by absorption score
        candidates.sort(key=lambda c: c.absorption_score, reverse=True)
        return candidates

    def _detect_splitting(
        self,
        decoder_weights: Tensor,
        features: Tensor,
        firing_rates: Tensor,
        activations: Tensor,
    ) -> List[SplitCluster]:
        """Detect clusters of features that may represent split concepts.

        Splitting signature: multiple features with similar decoder weights,
        correlated activation patterns, and a joint firing rate much higher
        than individual rates.

        Args:
            decoder_weights: (d_sae, d_model) decoder weight matrix.
            features: (n_samples, d_sae) encoded feature activations.
            firing_rates: (d_sae,) per-feature firing rates.
            activations: (n_samples, d_model) original activations for
                reconstruction quality measurement.

        Returns:
            List of SplitCluster groups.
        """
        d_sae = decoder_weights.size(0)

        # Compute cosine similarity between decoder weights
        W_normed = decoder_weights / (decoder_weights.norm(dim=1, keepdim=True) + 1e-8)
        sim_matrix = W_normed @ W_normed.T
        sim_matrix.fill_diagonal_(0)

        # Find clusters using greedy connected components above threshold
        visited: Set[int] = set()
        clusters = []

        for seed in range(d_sae):
            if seed in visited or firing_rates[seed].item() < 1e-5:
                continue

            # Find all features similar to seed
            similar = torch.where(sim_matrix[seed] > self.similarity_threshold)[0].tolist()
            if len(similar) < 2:
                continue

            cluster = [seed] + [s for s in similar if s not in visited]
            if len(cluster) < 2:
                continue

            visited.update(cluster)

            # Compute cluster metrics
            cluster_tensor = torch.tensor(cluster, device=features.device)
            cluster_features = features[:, cluster_tensor]

            # Mean pairwise similarity within cluster
            cluster_sims = []
            for ci in range(len(cluster)):
                for cj in range(ci + 1, len(cluster)):
                    cluster_sims.append(sim_matrix[cluster[ci], cluster[cj]].item())
            mean_sim = sum(cluster_sims) / max(len(cluster_sims), 1)

            # Joint firing rate (any feature in cluster fires)
            joint_active = (cluster_features > 0).any(dim=1).float().mean().item()

            # Individual firing rates
            individual_rates = [firing_rates[idx].item() for idx in cluster]

            # Reconstruction improvement: cluster vs best single
            recon_improvement = self._reconstruction_improvement(
                activations, features, decoder_weights, cluster
            )

            clusters.append(SplitCluster(
                feature_indices=cluster,
                mean_pairwise_similarity=mean_sim,
                joint_firing_rate=joint_active,
                individual_firing_rates=individual_rates,
                reconstruction_improvement=recon_improvement,
            ))

        return clusters

    def _compute_overlap(
        self, features: Tensor, idx_a: int, idx_b: int
    ) -> float:
        """Compute the activation overlap between two features.

        Args:
            features: (n_samples, d_sae) feature activations.
            idx_a: First feature index.
            idx_b: Second feature index.

        Returns:
            Fraction of samples where both features are active.
        """
        both_active = ((features[:, idx_a] > 0) & (features[:, idx_b] > 0)).float()
        return both_active.mean().item()

    def _reconstruction_improvement(
        self,
        activations: Tensor,
        features: Tensor,
        decoder_weights: Tensor,
        cluster_indices: List[int],
    ) -> float:
        """Measure how much better a cluster reconstructs vs single features.

        Args:
            activations: (n_samples, d_model) original activations.
            features: (n_samples, d_sae) encoded features.
            decoder_weights: (d_sae, d_model) decoder weight matrix.
            cluster_indices: Feature indices in the cluster.

        Returns:
            Relative improvement (>1 means cluster is better).
        """
        # Reconstruction using only the best single feature
        best_single_mse = float("inf")
        for idx in cluster_indices:
            single_recon = features[:, idx:idx + 1] * decoder_weights[idx:idx + 1]
            single_mse = (activations - single_recon).pow(2).mean().item()
            best_single_mse = min(best_single_mse, single_mse)

        # Reconstruction using the full cluster
        cluster_tensor = torch.tensor(cluster_indices, device=features.device)
        cluster_recon = features[:, cluster_tensor] @ decoder_weights[cluster_tensor]
        cluster_mse = (activations - cluster_recon).pow(2).mean().item()

        if cluster_mse < 1e-10:
            return 1.0

        return best_single_mse / (cluster_mse + 1e-10)

    def _get_decoder_weights(self) -> Tensor:
        """Extract decoder weight matrix from the SAE.

        Returns:
            (d_sae, d_model) decoder weights.
        """
        if hasattr(self.sae, 'W_dec'):
            return self.sae.W_dec.data
        raise AttributeError("SAE does not have W_dec attribute")
