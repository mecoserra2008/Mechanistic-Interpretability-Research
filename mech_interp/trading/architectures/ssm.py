"""Selective State Space Model (Mamba-style).

State space models like S4 and Mamba provide linear-time sequence
modeling that scales to very long sequences (100K+ steps) where
transformers become infeasible due to O(n^2) attention. For tick-level
financial data this is critical: a single trading day can have hundreds
of thousands of ticks.

The core recurrence is:
    h_t = A h_{t-1} + B x_t
    y_t = C h_t + D x_t

In the "selective" variant (Mamba), A, B, C are input-dependent, giving
the model the ability to selectively remember or forget based on input
content -- similar to gating in LSTMs but with linear recurrence.

This is a minimal reference implementation suitable for mechanistic
interpretability experiments on small models. For production use, see
the official `mamba-ssm` package.

Reference:
    Gu et al., "Efficiently Modeling Long Sequences with Structured
    State Spaces" (S4, ICLR 2022)
    Gu & Dao, "Mamba: Linear-Time Sequence Modeling with Selective
    State Spaces" (2024) - https://arxiv.org/abs/2312.00752
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class SSMConfig:
    """Configuration for a Selective State Space Model.

    Attributes:
        d_model: Hidden dimension.
        d_state: State vector dimension.
        expand: Expansion factor for internal projections.
        dt_rank: Rank of the dt projection ('auto' uses d_model/16).
        conv_kernel: 1D conv kernel size.
        bias: Whether to include bias terms.
    """

    d_model: int = 32
    d_state: int = 8
    expand: int = 2
    dt_rank: int = 0  # 0 = auto
    conv_kernel: int = 4
    bias: bool = False


class SelectiveSSM(nn.Module):
    """Minimal Selective State Space Model (Mamba-style).

    Args:
        cfg: SSMConfig.
    """

    def __init__(self, cfg: SSMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d_inner = cfg.d_model * cfg.expand
        self.d_inner = d_inner
        dt_rank = cfg.dt_rank if cfg.dt_rank > 0 else max(cfg.d_model // 16, 1)
        self.dt_rank = dt_rank

        # Input projection: d_model -> 2 * d_inner (for x and gate)
        self.in_proj = nn.Linear(cfg.d_model, 2 * d_inner, bias=cfg.bias)

        # 1D convolution along the sequence axis
        self.conv = nn.Conv1d(
            d_inner, d_inner,
            kernel_size=cfg.conv_kernel,
            padding=cfg.conv_kernel - 1,
            groups=d_inner,
        )

        # Selective SSM parameters: x_proj produces (dt, B, C)
        self.x_proj = nn.Linear(
            d_inner, dt_rank + 2 * cfg.d_state, bias=False,
        )
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)

        # A matrix: initialized as a stable discrete state space
        A = torch.arange(1, cfg.d_state + 1).float()
        A = A.unsqueeze(0).expand(d_inner, -1).contiguous()
        self.A_log = nn.Parameter(torch.log(A))  # log-parameterization
        self.D = nn.Parameter(torch.ones(d_inner))

        # Output projection
        self.out_proj = nn.Linear(d_inner, cfg.d_model, bias=cfg.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass of the selective SSM.

        Args:
            x: (batch, seq_len, d_model) input sequence.

        Returns:
            (batch, seq_len, d_model) output sequence.
        """
        batch, seq, _ = x.shape

        # Project and split
        xz = self.in_proj(x)  # (batch, seq, 2 * d_inner)
        x_in, z = xz.chunk(2, dim=-1)  # each (batch, seq, d_inner)

        # 1D conv along seq
        x_conv = x_in.transpose(1, 2)  # (batch, d_inner, seq)
        x_conv = self.conv(x_conv)[:, :, :seq]
        x_conv = x_conv.transpose(1, 2)  # (batch, seq, d_inner)
        x_act = F.silu(x_conv)

        # Selective parameters
        x_dbl = self.x_proj(x_act)  # (batch, seq, dt_rank + 2 * d_state)
        dt, B, C = torch.split(
            x_dbl,
            [self.dt_rank, self.cfg.d_state, self.cfg.d_state],
            dim=-1,
        )
        dt = F.softplus(self.dt_proj(dt))  # (batch, seq, d_inner)

        # State space recurrence (serial for clarity; real Mamba uses
        # a parallel scan algorithm)
        A = -torch.exp(self.A_log)  # (d_inner, d_state)
        h = torch.zeros(batch, self.d_inner, self.cfg.d_state, device=x.device)
        ys = []
        for t in range(seq):
            dt_t = dt[:, t, :]  # (batch, d_inner)
            B_t = B[:, t, :]  # (batch, d_state)
            C_t = C[:, t, :]  # (batch, d_state)
            x_t = x_act[:, t, :]  # (batch, d_inner)

            # Discretize A and B
            dA = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))  # (batch, d_inner, d_state)
            dB = dt_t.unsqueeze(-1) * B_t.unsqueeze(1)  # (batch, d_inner, d_state)

            h = dA * h + dB * x_t.unsqueeze(-1)
            y_t = (h * C_t.unsqueeze(1)).sum(dim=-1)  # (batch, d_inner)
            ys.append(y_t)

        y = torch.stack(ys, dim=1)  # (batch, seq, d_inner)
        y = y + self.D.unsqueeze(0).unsqueeze(0) * x_act

        # Gate with z
        y = y * F.silu(z)
        return self.out_proj(y)
