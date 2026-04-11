"""Combinatorial Purged K-Fold Cross-Validation.

Standard k-fold CV leaks information across folds when samples are
serially correlated (as they always are in finance). Lopez de Prado's
Purged K-Fold CV solves this by:

1. **Purging**: removing training samples whose *label period* overlaps
   the test set. For example, if a label uses 5 future days of data,
   training samples in the 5 days before a test fold are purged.
2. **Embargo**: leaving a gap after each test fold to prevent
   information from the test set leaking into the next training window
   via long-memory effects.

Reference:
    Lopez de Prado, "Advances in Financial Machine Learning" (Wiley 2018)
    Chapter 7: Cross-Validation in Finance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import torch
from torch import Tensor


def purged_splits(
    n_samples: int,
    n_splits: int = 5,
    label_period: int = 1,
    embargo_period: int = 1,
) -> List[Tuple[List[int], List[int]]]:
    """Generate purged K-fold train/test index pairs.

    Args:
        n_samples: Total number of samples.
        n_splits: Number of folds.
        label_period: Number of steps a label looks ahead.
        embargo_period: Additional buffer after each test fold.

    Returns:
        List of (train_indices, test_indices) pairs.
    """
    if n_samples <= 0 or n_splits < 2:
        return []

    fold_size = n_samples // n_splits
    splits: List[Tuple[List[int], List[int]]] = []

    for fold in range(n_splits):
        test_start = fold * fold_size
        test_end = test_start + fold_size if fold < n_splits - 1 else n_samples
        test_indices = list(range(test_start, test_end))

        # Purge: remove training samples whose label overlaps test set
        purged_start = max(0, test_start - label_period)
        purged_end = min(n_samples, test_end + embargo_period)

        train_indices = [
            i for i in range(n_samples)
            if i < purged_start or i >= purged_end
        ]
        splits.append((train_indices, test_indices))

    return splits


class PurgedKFoldCV:
    """Purged K-Fold CV as an iterator.

    Args:
        n_splits: Number of folds.
        label_period: Label look-ahead horizon (steps).
        embargo_period: Embargo period after each test fold.
    """

    def __init__(
        self,
        n_splits: int = 5,
        label_period: int = 1,
        embargo_period: int = 1,
    ) -> None:
        self.n_splits = n_splits
        self.label_period = label_period
        self.embargo_period = embargo_period

    def split(
        self, n_samples: int,
    ) -> Iterator[Tuple[List[int], List[int]]]:
        """Yield (train_idx, test_idx) pairs for CV."""
        for split in purged_splits(
            n_samples,
            self.n_splits,
            self.label_period,
            self.embargo_period,
        ):
            yield split

    def split_tensor(
        self, x: Tensor, y: Tensor,
    ) -> Iterator[Tuple[Tensor, Tensor, Tensor, Tensor]]:
        """Yield (x_train, y_train, x_test, y_test) pairs."""
        for train_idx, test_idx in self.split(x.size(0)):
            train_tensor = torch.tensor(train_idx, dtype=torch.long)
            test_tensor = torch.tensor(test_idx, dtype=torch.long)
            yield (
                x.index_select(0, train_tensor),
                y.index_select(0, train_tensor),
                x.index_select(0, test_tensor),
                y.index_select(0, test_tensor),
            )
