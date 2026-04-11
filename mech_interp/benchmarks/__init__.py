"""Benchmarks for mechanistic interpretability.

Standardized tasks and evaluation suites for comparing interpretability
methods:

- **IOI Benchmark**: Indirect Object Identification task from Wang et al.
  2022. The canonical benchmark for circuit discovery methods.
- **SAE Benchmark**: Multi-metric evaluation suite for SAEs, including
  reconstruction fidelity, feature sparsity, and downstream task
  preservation (SAEBench-style).
- **Circuit Benchmark**: A collection of tasks with known ground-truth
  circuits for benchmarking ACDC, DAS, causal scrubbing, etc.

References:
    Wang et al., "Interpretability in the Wild: a Circuit for Indirect
    Object Identification in GPT-2 small" (ICLR 2023)
    Karvonen et al., "SAEBench: A Comprehensive Benchmark for Sparse
    Autoencoders" (2024)
"""

from mech_interp.benchmarks.ioi import (
    IOIBenchmark,
    IOIResult,
    IOIDataset,
)
from mech_interp.benchmarks.sae_benchmarks import (
    SAEBenchmark,
    SAEBenchmarkResult,
)
from mech_interp.benchmarks.circuit_benchmarks import (
    CircuitBenchmark,
    CircuitBenchmarkResult,
    BenchmarkTask,
)

__all__ = [
    "IOIBenchmark",
    "IOIResult",
    "IOIDataset",
    "SAEBenchmark",
    "SAEBenchmarkResult",
    "CircuitBenchmark",
    "CircuitBenchmarkResult",
    "BenchmarkTask",
]
