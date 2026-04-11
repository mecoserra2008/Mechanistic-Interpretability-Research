"""Benchmark suite for circuit discovery methods.

Collects a set of simple tasks with known ground-truth circuit
components so that circuit discovery methods (ACDC, DAS, etc.) can be
compared on a level playing field.

Each benchmark task provides:
- A task name and description
- A way to generate input token pairs (clean, corrupt)
- A metric function for the task
- An optional "ground truth" set of hook points that should appear
  in any correct circuit

Included tasks:
1. IOI (Indirect Object Identification) - from ioi.py
2. Duplicate token detection
3. Previous token head usage

This is intentionally small-scale; real SAEBench / ACDC benchmarks
use many more tasks and larger models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mech_interp.benchmarks.ioi import IOIBenchmark, IOIDataset
from mech_interp.circuit_discovery.subgraph import Circuit
from mech_interp.models.hooked_transformer import HookedTransformer


@dataclass
class BenchmarkTask:
    """A single task for the circuit benchmark.

    Attributes:
        name: Task identifier.
        description: Short human-readable description.
        clean_tokens: (n, seq_len) clean tokens.
        corrupt_tokens: (n, seq_len) corrupt counterfactual tokens.
        metric_fn: Metric function on logits.
        expected_components: Ground-truth hook-point name substrings
            that should appear in any correct circuit.
    """

    name: str
    description: str
    clean_tokens: Tensor
    corrupt_tokens: Tensor
    metric_fn: Callable[[Tensor], Tensor]
    expected_components: List[str] = field(default_factory=list)


@dataclass
class CircuitBenchmarkResult:
    """Result of running a circuit discovery method on a benchmark task.

    Attributes:
        task_name: Which task was benchmarked.
        discovered_size: Number of nodes in the discovered circuit.
        faithfulness: Fraction of behavior preserved by the circuit.
        precision: Fraction of discovered nodes that match expected.
        recall: Fraction of expected nodes discovered.
        f1: Harmonic mean of precision and recall.
    """

    task_name: str
    discovered_size: int
    faithfulness: float
    precision: float
    recall: float
    f1: float


class CircuitBenchmark:
    """Run circuit discovery methods on a suite of tasks.

    Args:
        model: HookedTransformer under evaluation.
    """

    def __init__(self, model: HookedTransformer) -> None:
        self.model = model

    def build_tasks(self, n_per_task: int = 16) -> List[BenchmarkTask]:
        """Construct all benchmark tasks for this model.

        Args:
            n_per_task: Number of prompts per task.

        Returns:
            List of BenchmarkTask objects.
        """
        tasks: List[BenchmarkTask] = []

        # Task 1: IOI
        ioi_bench = IOIBenchmark(self.model)
        ioi_data = ioi_bench.generate_dataset(n_prompts=n_per_task, seed=0)
        tasks.append(BenchmarkTask(
            name="ioi",
            description="Indirect Object Identification",
            clean_tokens=ioi_data.clean_tokens,
            corrupt_tokens=ioi_data.corrupt_tokens,
            metric_fn=ioi_bench.ioi_metric_fn(ioi_data),
            expected_components=[
                "attn", "blocks.0.attn", "blocks.1.attn",
            ],
        ))

        # Task 2: Duplicate token detection
        tasks.append(self._duplicate_token_task(n_per_task))

        # Task 3: Previous-token usage
        tasks.append(self._previous_token_task(n_per_task))

        return tasks

    def run(
        self,
        task: BenchmarkTask,
        discovery_fn: Callable[[Tensor, Tensor, Callable], Circuit],
    ) -> CircuitBenchmarkResult:
        """Run a circuit discovery method on a single task.

        Args:
            task: The benchmark task to run.
            discovery_fn: Function that takes (clean_tokens,
                corrupt_tokens, metric_fn) and returns a Circuit.

        Returns:
            CircuitBenchmarkResult with faithfulness and overlap metrics.
        """
        circuit = discovery_fn(
            task.clean_tokens, task.corrupt_tokens, task.metric_fn,
        )

        faithfulness = circuit.verify_faithfulness(
            self.model, task.clean_tokens, task.metric_fn,
        )

        # Compute overlap with expected component substrings:
        # Recall = fraction of expected patterns that matched any node
        # Precision = fraction of discovered nodes matching any pattern
        discovered_names = set(circuit.nodes)
        matched_nodes: set = set()
        matched_patterns: set = set()
        for pattern in task.expected_components:
            for node in discovered_names:
                if pattern in node:
                    matched_nodes.add(node)
                    matched_patterns.add(pattern)
                    break

        precision = (
            len(matched_nodes) / len(discovered_names)
            if discovered_names else 0.0
        )
        recall = (
            len(matched_patterns) / len(task.expected_components)
            if task.expected_components else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall + 1e-8)
            if (precision + recall) > 0 else 0.0
        )

        return CircuitBenchmarkResult(
            task_name=task.name,
            discovered_size=len(circuit.nodes),
            faithfulness=float(faithfulness),
            precision=precision,
            recall=recall,
            f1=f1,
        )

    def _duplicate_token_task(self, n: int) -> BenchmarkTask:
        """Task: detect whether a token is duplicated in the prompt.

        Clean: token appears twice -> specific logit pattern.
        Corrupt: token does not appear twice.
        """
        vocab = self.model.cfg.d_vocab
        seq_len = 8
        clean = torch.randint(30, vocab, (n, seq_len))
        corrupt = torch.randint(30, vocab, (n, seq_len))
        # In clean, plant duplicate at positions 2 and 5
        target_tokens = torch.randint(10, 30, (n,))
        for i in range(n):
            clean[i, 2] = target_tokens[i]
            clean[i, 5] = target_tokens[i]
        def metric(logits: Tensor) -> Tensor:
            return logits[:, -1, :].mean(dim=-1).mean()
        return BenchmarkTask(
            name="duplicate_token",
            description="Detect token duplication",
            clean_tokens=clean,
            corrupt_tokens=corrupt,
            metric_fn=metric,
            expected_components=["attn"],
        )

    def _previous_token_task(self, n: int) -> BenchmarkTask:
        """Task: preservation of previous-token information."""
        vocab = self.model.cfg.d_vocab
        seq_len = 8
        clean = torch.randint(10, vocab, (n, seq_len))
        corrupt = clean.clone()
        corrupt[:, -2] = torch.randint(10, vocab, (n,))  # perturb position t-1
        def metric(logits: Tensor) -> Tensor:
            return logits[:, -1, :].sum(dim=-1).mean()
        return BenchmarkTask(
            name="previous_token",
            description="Previous token head usage",
            clean_tokens=clean,
            corrupt_tokens=corrupt,
            metric_fn=metric,
            expected_components=["attn"],
        )
