"""Tests for benchmarks: IOI, SAE benchmark, circuit benchmark."""

import torch
import pytest

from mech_interp.benchmarks import (
    IOIBenchmark, IOIResult, IOIDataset,
    SAEBenchmark, SAEBenchmarkResult,
    CircuitBenchmark, CircuitBenchmarkResult, BenchmarkTask,
)
from mech_interp.circuit_discovery.subgraph import Circuit
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.sae import SAEConfig, StandardSAE


@pytest.fixture
def tiny_model():
    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    return HookedTransformer(cfg)


class TestIOIBenchmark:
    """Test the IOI benchmark."""

    def test_creation(self, tiny_model):
        bench = IOIBenchmark(tiny_model)
        assert bench.seq_len > 0

    def test_generate_dataset(self, tiny_model):
        bench = IOIBenchmark(tiny_model, seq_len=10)
        dataset = bench.generate_dataset(n_prompts=8)
        assert isinstance(dataset, IOIDataset)
        assert dataset.clean_tokens.shape == (8, 10)
        assert dataset.corrupt_tokens.shape == (8, 10)
        assert dataset.io_tokens.shape == (8,)
        assert dataset.s_tokens.shape == (8,)

    def test_evaluate(self, tiny_model):
        bench = IOIBenchmark(tiny_model)
        result = bench.evaluate()
        assert isinstance(result, IOIResult)
        assert isinstance(result.logit_diff, float)
        assert 0.0 <= result.accuracy <= 1.0

    def test_metric_fn(self, tiny_model):
        bench = IOIBenchmark(tiny_model)
        dataset = bench.generate_dataset(n_prompts=4)
        metric = bench.ioi_metric_fn(dataset)
        logits = tiny_model(dataset.clean_tokens)
        val = metric(logits)
        assert val.dim() == 0  # scalar


class TestSAEBenchmark:
    """Test SAE benchmarking."""

    def test_creation(self):
        sae = StandardSAE(SAEConfig(d_model=16, d_sae=32, device="cpu"))
        bench = SAEBenchmark(sae)
        assert bench.sae is sae

    def test_evaluate_basic(self):
        sae = StandardSAE(SAEConfig(d_model=16, d_sae=32, device="cpu"))
        bench = SAEBenchmark(sae)
        acts = torch.randn(100, 16)
        result = bench.evaluate(acts)
        assert isinstance(result, SAEBenchmarkResult)
        assert result.mse >= 0
        assert 0 <= result.composite_score <= 1.0

    def test_evaluate_with_loss_recovery(self, tiny_model):
        sae = StandardSAE(SAEConfig(d_model=32, d_sae=64, device="cpu"))
        bench = SAEBenchmark(
            sae, model=tiny_model,
            hook_point="blocks.0.hook_resid_post",
        )
        _, cache = tiny_model.run_with_cache(torch.randint(0, 100, (2, 8)))
        acts = cache["blocks.0.hook_resid_post"].reshape(-1, 32)
        tokens = torch.randint(0, 100, (2, 8))
        result = bench.evaluate(acts, tokens=tokens)
        # loss_recovered is computed when model+tokens provided
        assert isinstance(result.loss_recovered, float)


class TestCircuitBenchmark:
    """Test circuit benchmark."""

    def test_creation(self, tiny_model):
        bench = CircuitBenchmark(tiny_model)
        assert bench.model is tiny_model

    def test_build_tasks(self, tiny_model):
        bench = CircuitBenchmark(tiny_model)
        tasks = bench.build_tasks(n_per_task=4)
        assert len(tasks) >= 3
        for task in tasks:
            assert isinstance(task, BenchmarkTask)
            assert task.clean_tokens.shape == task.corrupt_tokens.shape

    def test_run_with_full_circuit(self, tiny_model):
        bench = CircuitBenchmark(tiny_model)
        tasks = bench.build_tasks(n_per_task=4)
        task = tasks[0]

        def discovery_fn(clean, corrupt, metric):
            circuit = Circuit()
            for name in tiny_model.hook_point_names():
                circuit.add_node(name)
            return circuit

        result = bench.run(task, discovery_fn)
        assert isinstance(result, CircuitBenchmarkResult)
        assert 0 <= result.precision <= 1.0
        assert 0 <= result.recall <= 1.0
