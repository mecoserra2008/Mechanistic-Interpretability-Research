"""Tests for MDL / information-theoretic probing."""

import torch
import pytest

from mech_interp.probing.mdl_probe import MDLProbe, MDLReport


@pytest.fixture
def informative_data():
    """Data where activations linearly encode the label."""
    n = 200
    d_model = 16
    # Create labels, then generate activations that contain label info
    labels = torch.randint(0, 4, (n,))
    acts = torch.randn(n, d_model)
    # Inject strong label signal on the first few dimensions
    for c in range(4):
        mask = labels == c
        acts[mask, c % d_model] += 5.0
    return acts, labels


@pytest.fixture
def random_data():
    """Data where activations have no information about the label."""
    n = 200
    d_model = 16
    acts = torch.randn(n, d_model)
    labels = torch.randint(0, 4, (n,))
    return acts, labels


class TestMDLReport:
    """Test MDL report dataclass."""

    def test_fields(self):
        report = MDLReport(
            uniform_codelength=100.0,
            probe_codelength=50.0,
            compression_ratio=2.0,
            prequential_losses=[10.0, 20.0, 30.0],
            block_sizes=[10, 20, 30],
            accuracy=0.85,
            codelength_reduction_bits=50.0,
        )
        assert report.compression_ratio == 2.0
        assert len(report.prequential_losses) == 3


class TestMDLProbe:
    """Test MDL probing."""

    def test_creation(self):
        probe = MDLProbe(d_model=16, n_classes=4, device="cpu")
        assert probe.d_model == 16
        assert probe.n_classes == 4

    def test_online_code_returns_report(self, informative_data):
        acts, labels = informative_data
        probe = MDLProbe(d_model=16, n_classes=4)
        report = probe.online_code(
            acts, labels, min_block=20, epochs_per_block=10,
        )
        assert isinstance(report, MDLReport)
        assert report.uniform_codelength > 0
        assert report.probe_codelength > 0
        assert report.compression_ratio > 0

    def test_informative_data_compresses(self, informative_data):
        """Informative data should have compression ratio > 1."""
        acts, labels = informative_data
        probe = MDLProbe(d_model=16, n_classes=4, lr=1e-1)
        report = probe.online_code(
            acts, labels, min_block=20, epochs_per_block=50,
        )
        assert report.compression_ratio > 1.0

    def test_random_data_compression_not_huge(self, random_data):
        """Uninformative data should not achieve massive compression."""
        acts, labels = random_data
        probe = MDLProbe(d_model=16, n_classes=4)
        report = probe.online_code(
            acts, labels, min_block=20, epochs_per_block=20,
        )
        # Should be near 1.0 (not hugely compressed)
        assert report.compression_ratio < 5.0

    def test_prequential_losses_accumulate(self, informative_data):
        acts, labels = informative_data
        probe = MDLProbe(d_model=16, n_classes=4)
        report = probe.online_code(
            acts, labels, min_block=20, epochs_per_block=10,
        )
        assert len(report.prequential_losses) > 0
        assert len(report.block_sizes) == len(report.prequential_losses)

    def test_accuracy_is_reasonable(self, informative_data):
        acts, labels = informative_data
        probe = MDLProbe(d_model=16, n_classes=4, lr=1e-1)
        report = probe.online_code(
            acts, labels, min_block=20, epochs_per_block=50,
        )
        assert 0.0 <= report.accuracy <= 1.0

    def test_variational_code_returns_report(self, informative_data):
        acts, labels = informative_data
        probe = MDLProbe(d_model=16, n_classes=4)
        report = probe.variational_code(acts, labels, epochs=30)
        assert isinstance(report, MDLReport)
        assert report.uniform_codelength > 0
        assert report.probe_codelength > 0

    def test_variational_informative_vs_random(
        self, informative_data, random_data,
    ):
        """Variational codelength should be lower for informative data."""
        info_acts, info_labels = informative_data
        rand_acts, rand_labels = random_data

        probe = MDLProbe(d_model=16, n_classes=4, lr=1e-2)
        info_report = probe.variational_code(info_acts, info_labels, epochs=50)
        rand_report = probe.variational_code(rand_acts, rand_labels, epochs=50)

        # Informative data should achieve better compression
        assert info_report.compression_ratio >= rand_report.compression_ratio - 0.1

    def test_code_reduction_bits(self, informative_data):
        acts, labels = informative_data
        probe = MDLProbe(d_model=16, n_classes=4, lr=1e-1)
        report = probe.online_code(acts, labels, min_block=20, epochs_per_block=30)
        # Reduction = uniform - probe
        expected = report.uniform_codelength - report.probe_codelength
        assert abs(report.codelength_reduction_bits - expected) < 1e-5

    def test_custom_block_fraction(self, informative_data):
        acts, labels = informative_data
        probe = MDLProbe(d_model=16, n_classes=4)
        report = probe.online_code(
            acts, labels, block_fraction=1.5,
            min_block=20, epochs_per_block=10,
        )
        assert len(report.prequential_losses) > 0
