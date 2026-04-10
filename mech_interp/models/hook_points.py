"""Hook point infrastructure for intercepting and modifying activations.

This module provides the HookPoint class, the fundamental building block for
mechanistic interpretability. Every significant activation in the transformer
gets a HookPoint, allowing researchers to cache, inspect, and modify activations
during the forward pass.

Reference:
    Inspired by TransformerLens (Nanda, 2022) and the hook-based approach to
    interpretability described in "A Mathematical Framework for Transformer
    Circuits" (Elhage et al., 2021).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor


HookFunction = Callable[[Tensor, "HookPoint"], Optional[Tensor]]


class HookPoint(nn.Module):
    """A module that acts as an identity but allows hooks to be attached.

    HookPoints are placed at every significant activation site in the model.
    They pass data through unchanged by default, but allow:
    - Caching activations for later inspection
    - Modifying activations in-place during the forward pass
    - Computing gradients with respect to specific activations

    Example:
        hook = HookPoint(name="blocks.0.attn.hook_pattern")
        hook.add_hook(lambda x, hp: x * 2)  # Double all attention patterns
        output = hook(attention_pattern)  # Will return 2 * attention_pattern
    """

    def __init__(self, name: str = "") -> None:
        super().__init__()
        self.name = name
        self._fwd_hooks_custom: List[Tuple[str, HookFunction]] = []
        self._bwd_hooks_custom: List[Tuple[str, HookFunction]] = []

    def forward(self, x: Tensor) -> Tensor:
        """Pass the tensor through, applying any registered hooks.

        Args:
            x: Input activation tensor.

        Returns:
            Possibly modified activation tensor.
        """
        for _name, hook_fn in self._fwd_hooks_custom:
            result = hook_fn(x, self)
            if result is not None:
                x = result
        return x

    def add_hook(
        self,
        hook_fn: HookFunction,
        direction: str = "fwd",
        hook_name: str = "",
    ) -> None:
        """Register a hook function.

        Args:
            hook_fn: Function taking (tensor, hook_point) and returning
                     an optional modified tensor. If None is returned,
                     the original tensor is kept.
            direction: "fwd" for forward hooks, "bwd" for backward hooks.
            hook_name: Optional name identifier for this hook.
        """
        if direction == "fwd":
            self._fwd_hooks_custom.append((hook_name, hook_fn))
        elif direction == "bwd":
            self._bwd_hooks_custom.append((hook_name, hook_fn))
        else:
            raise ValueError(f"direction must be 'fwd' or 'bwd', got '{direction}'")

    def remove_hooks(self, direction: str = "both") -> None:
        """Remove all registered hooks.

        Args:
            direction: "fwd", "bwd", or "both".
        """
        if direction in ("fwd", "both"):
            self._fwd_hooks_custom.clear()
        if direction in ("bwd", "both"):
            self._bwd_hooks_custom.clear()

    def has_hooks(self) -> bool:
        """Check if any hooks are registered."""
        return bool(self._fwd_hooks_custom or self._bwd_hooks_custom)

    def __repr__(self) -> str:
        n_fwd = len(self._fwd_hooks_custom)
        n_bwd = len(self._bwd_hooks_custom)
        return f"HookPoint(name='{self.name}', fwd_hooks={n_fwd}, bwd_hooks={n_bwd})"
