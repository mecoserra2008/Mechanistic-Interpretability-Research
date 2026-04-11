"""Indirect Object Identification (IOI) benchmark.

The IOI task is the canonical circuit-discovery benchmark. Given a
prompt like:
    "When John and Mary went to the store, John gave a drink to ___"
the model should predict "Mary" (the indirect object, not "John",
who is the subject).

Wang et al. (ICLR 2023) identified a specific circuit in GPT-2 small
involving duplicate-token heads, S-inhibition heads, and name-mover
heads that implement this behavior. The IOI task has since become
the standard benchmark for testing circuit discovery algorithms.

This module provides:
1. **IOIDataset**: a generator for synthetic IOI prompts (no tokenizer
   needed - uses abstract name tokens) suitable for small test models
2. **IOIBenchmark**: a runner that evaluates a circuit discovery method
   against the task

Reference:
    Wang et al., "Interpretability in the Wild: a Circuit for Indirect
    Object Identification in GPT-2 small" (ICLR 2023)
    https://arxiv.org/abs/2211.00593
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer


@dataclass
class IOIResult:
    """Result of running the IOI benchmark.

    Attributes:
        logit_diff: Mean logit difference (IO - S) on the dataset.
        accuracy: Fraction of prompts where the IO logit beat the S logit.
        discovered_components: Components from circuit discovery.
        faithfulness: Fraction of behavior preserved by the circuit.
        discovered_circuit_size: Number of components in the circuit.
    """

    logit_diff: float
    accuracy: float
    discovered_components: List[str] = field(default_factory=list)
    faithfulness: float = 0.0
    discovered_circuit_size: int = 0


@dataclass
class IOIDataset:
    """Synthetic IOI dataset with abstract token ids.

    Generates token sequences of the form:
        [NAME_A] [NAME_B] [FILLER] [NAME_A] -> should predict [NAME_B]

    The model is expected to attend to the duplicated name (A) and
    copy the non-duplicated name (B) to the final position. Real IOI
    prompts are more complex, but this minimal version reproduces
    the core structure and works with tiny test models.

    Attributes:
        clean_tokens: (n, seq_len) clean IOI tokens.
        corrupt_tokens: (n, seq_len) corrupted tokens where subject
            and IO are swapped.
        io_tokens: (n,) indirect object tokens (correct answers).
        s_tokens: (n,) subject tokens (wrong answers).
    """

    clean_tokens: Tensor
    corrupt_tokens: Tensor
    io_tokens: Tensor
    s_tokens: Tensor


class IOIBenchmark:
    """Run the IOI benchmark on a model.

    Args:
        model: HookedTransformer to benchmark.
        seq_len: Sequence length for generated prompts.
    """

    def __init__(
        self,
        model: HookedTransformer,
        seq_len: int = 10,
    ) -> None:
        self.model = model
        self.seq_len = seq_len

    def generate_dataset(
        self,
        n_prompts: int = 32,
        n_names: int = 10,
        seed: Optional[int] = None,
    ) -> IOIDataset:
        """Generate a synthetic IOI dataset.

        Args:
            n_prompts: Number of prompts to generate.
            n_names: Number of distinct "name" tokens to sample from.
            seed: Optional random seed.

        Returns:
            IOIDataset with clean/corrupt tokens and answer targets.
        """
        if seed is not None:
            torch.manual_seed(seed)

        vocab = self.model.cfg.d_vocab
        n_names = min(n_names, vocab - 20)
        # Reserve the first n_names token ids as "names"
        name_pool = torch.arange(10, 10 + n_names)

        clean = torch.zeros(n_prompts, self.seq_len, dtype=torch.long)
        corrupt = torch.zeros(n_prompts, self.seq_len, dtype=torch.long)
        io_answers = torch.zeros(n_prompts, dtype=torch.long)
        s_answers = torch.zeros(n_prompts, dtype=torch.long)

        for i in range(n_prompts):
            # Pick two distinct names
            idx_a, idx_b = torch.randperm(n_names)[:2].tolist()
            name_a = name_pool[idx_a].item()
            name_b = name_pool[idx_b].item()

            # Fill with arbitrary filler tokens
            filler = torch.randint(
                30, vocab, (self.seq_len,), dtype=torch.long,
            )

            # Clean: pattern "... name_a ... name_b ... name_a" -> predict name_b
            clean_row = filler.clone()
            clean_row[2] = name_a
            clean_row[4] = name_b  # IO
            clean_row[-1] = name_a  # duplicated subject at end
            clean[i] = clean_row

            # Corrupt: swap subject and IO -> should predict name_a
            corrupt_row = filler.clone()
            corrupt_row[2] = name_b
            corrupt_row[4] = name_a
            corrupt_row[-1] = name_b
            corrupt[i] = corrupt_row

            io_answers[i] = name_b
            s_answers[i] = name_a

        return IOIDataset(
            clean_tokens=clean,
            corrupt_tokens=corrupt,
            io_tokens=io_answers,
            s_tokens=s_answers,
        )

    @torch.no_grad()
    def evaluate(
        self,
        dataset: Optional[IOIDataset] = None,
    ) -> IOIResult:
        """Evaluate the model on the IOI task.

        Args:
            dataset: Optional pre-generated dataset. If None, generates
                a fresh dataset.

        Returns:
            IOIResult with logit difference and accuracy.
        """
        if dataset is None:
            dataset = self.generate_dataset()

        logits = self.model(dataset.clean_tokens)
        last_logits = logits[:, -1, :]  # (n, vocab)

        # Logit difference: IO - S
        io_logit = last_logits.gather(1, dataset.io_tokens.unsqueeze(1))
        s_logit = last_logits.gather(1, dataset.s_tokens.unsqueeze(1))
        logit_diff = (io_logit - s_logit).mean().item()
        accuracy = (io_logit > s_logit).float().mean().item()

        return IOIResult(
            logit_diff=logit_diff,
            accuracy=accuracy,
        )

    def ioi_metric_fn(self, dataset: IOIDataset) -> Callable[[Tensor], Tensor]:
        """Return a metric function for circuit discovery on this dataset.

        The metric is the logit difference (IO - S), which circuit
        discovery methods should try to preserve.

        Args:
            dataset: The IOI dataset.

        Returns:
            Callable that takes logits and returns a scalar.
        """
        io = dataset.io_tokens
        s = dataset.s_tokens

        def metric(logits: Tensor) -> Tensor:
            last = logits[:, -1, :]
            io_l = last.gather(1, io.unsqueeze(1).to(last.device))
            s_l = last.gather(1, s.unsqueeze(1).to(last.device))
            return (io_l - s_l).mean()

        return metric
