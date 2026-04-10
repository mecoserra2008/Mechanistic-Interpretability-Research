"""Device detection and management utilities."""

from __future__ import annotations

import torch


def get_device(device: str | None = None) -> torch.device:
    """Return the best available device, or the one explicitly requested.

    Args:
        device: Explicit device string (e.g. "cpu", "cuda", "cuda:0").
                If None, auto-detects CUDA > MPS > CPU.

    Returns:
        A torch.device instance.
    """
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_device(tensor: torch.Tensor, device: str | torch.device | None = None) -> torch.Tensor:
    """Move a tensor to the specified device (or best available)."""
    if device is None:
        device = get_device()
    elif isinstance(device, str):
        device = torch.device(device)
    return tensor.to(device)
