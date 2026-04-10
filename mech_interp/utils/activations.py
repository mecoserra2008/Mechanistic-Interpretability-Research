"""Activation caching and manipulation utilities."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import torch
from torch import Tensor


class ActivationCache:
    """Cache for storing and retrieving model activations by hook name.

    Supports dictionary-style access, iteration, and filtering by name patterns.

    Example:
        cache = ActivationCache()
        cache["blocks.0.attn.hook_pattern"] = attn_pattern_tensor
        pattern = cache["blocks.0.attn.hook_pattern"]
    """

    def __init__(self) -> None:
        self._cache: Dict[str, Tensor] = {}

    def __setitem__(self, key: str, value: Tensor) -> None:
        self._cache[key] = value

    def __getitem__(self, key: str) -> Tensor:
        return self._cache[key]

    def __contains__(self, key: str) -> bool:
        return key in self._cache

    def __len__(self) -> int:
        return len(self._cache)

    def __iter__(self):
        return iter(self._cache)

    def keys(self) -> list[str]:
        return list(self._cache.keys())

    def values(self) -> list[Tensor]:
        return list(self._cache.values())

    def items(self):
        return self._cache.items()

    def clear(self) -> None:
        """Remove all cached activations."""
        self._cache.clear()

    def filter(self, names_filter: Optional[Callable[[str], bool]] = None) -> "ActivationCache":
        """Return a new cache containing only entries matching the filter.

        Args:
            names_filter: A callable that returns True for hook names to keep.
                          If None, returns a copy of the full cache.
        """
        filtered = ActivationCache()
        for name, value in self._cache.items():
            if names_filter is None or names_filter(name):
                filtered[name] = value
        return filtered

    def apply_to_all(self, fn: Callable[[Tensor], Tensor]) -> "ActivationCache":
        """Apply a function to all cached tensors and return a new cache."""
        result = ActivationCache()
        for name, value in self._cache.items():
            result[name] = fn(value)
        return result

    def stack_activations(self, names: List[str], dim: int = 0) -> Tensor:
        """Stack specified activations along a dimension.

        Args:
            names: List of hook names to stack.
            dim: Dimension along which to stack.

        Returns:
            Stacked tensor.
        """
        tensors = [self._cache[name] for name in names]
        return torch.stack(tensors, dim=dim)

    def accumulated_residual(self, layer: int, include_mlp: bool = True) -> Tensor:
        """Get the residual stream at a specific layer.

        Args:
            layer: Layer index.
            include_mlp: If True, includes the MLP output at this layer.

        Returns:
            Residual stream tensor at the specified layer.
        """
        hook_name = f"blocks.{layer}.hook_resid_{'post' if include_mlp else 'mid'}"
        if hook_name in self._cache:
            return self._cache[hook_name]
        raise KeyError(f"Activation '{hook_name}' not found in cache. "
                       f"Available: {list(self._cache.keys())}")
