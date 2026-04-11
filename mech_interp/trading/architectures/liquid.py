"""Liquid Neural Networks (Closed-form Continuous-time Cells).

Liquid neural networks are continuous-time recurrent networks where
the time-constant of each neuron is *input-dependent*. This gives
them the ability to adapt their temporal dynamics on the fly, which
is particularly useful for noisy financial time series with irregular
spacing (tick data, missing bars).

Closed-form Continuous-time (CfC) cells approximate the ODE solution
of the full liquid network in closed form, so they are fast to
evaluate and can be trained like standard RNNs.

Dynamics (simplified):
    tau(x, h) dh/dt = -h + sigma(W_in x + W_hh h + b)

CfC closed-form update:
    h' = f(x, h) * sigmoid(-beta * (|W_in x + W_hh h| + 1))
       + (1 - f(x, h)) * tanh(W_in x + W_hh h)

Properties for trading:
- ~10x fewer parameters than LSTMs for the same capacity
- Handles irregular sampling natively (can pass dt as input)
- More robust to noise due to the built-in time-constant modulation
- Provably universal approximators of continuous-time dynamics

Reference:
    Hasani et al., "Closed-form continuous-time neural networks"
    (Nature Machine Intelligence, 2022)
    https://www.nature.com/articles/s42256-022-00556-7
    Hasani et al., "Liquid Time-constant Networks" (AAAI 2021)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class LiquidConfig:
    """Configuration for a Liquid Neural Network.

    Attributes:
        input_size: Input feature dimension.
        hidden_size: Hidden state dimension.
        output_size: Output dimension.
        num_layers: Number of stacked CfC cells.
        dt: Default time step (for non-irregular sampling).
        use_time_input: Whether to accept dt as an input to each step.
    """

    input_size: int = 4
    hidden_size: int = 16
    output_size: int = 1
    num_layers: int = 1
    dt: float = 1.0
    use_time_input: bool = False


class CfCCell(nn.Module):
    """Closed-form Continuous-time cell.

    Args:
        input_size: Input dimension.
        hidden_size: Hidden state dimension.
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Time-constant network
        self.W_tau = nn.Linear(input_size + hidden_size, hidden_size)
        # Gate network
        self.W_gate = nn.Linear(input_size + hidden_size, hidden_size)
        # Feed-forward for the "fast" path
        self.W_fast = nn.Linear(input_size + hidden_size, hidden_size)
        # Feed-forward for the "slow" path
        self.W_slow = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(
        self,
        x: Tensor,
        h: Tensor,
        dt: Optional[Tensor] = None,
    ) -> Tensor:
        """Single CfC step.

        Args:
            x: (batch, input_size) input at this time step.
            h: (batch, hidden_size) previous hidden state.
            dt: Optional (batch, 1) time step. If None, uses 1.0.

        Returns:
            (batch, hidden_size) new hidden state.
        """
        xh = torch.cat([x, h], dim=-1)

        # Fast and slow paths
        fast = torch.tanh(self.W_fast(xh))
        slow = torch.tanh(self.W_slow(xh))

        # Time-constant modulation (input-dependent)
        tau = F.softplus(self.W_tau(xh)) + 1e-3

        # Gate controls the mixture
        gate = torch.sigmoid(self.W_gate(xh))

        # Closed-form approximation of the ODE solution
        if dt is None:
            dt = torch.ones_like(tau[..., :1])
        decay = torch.exp(-dt / tau)
        h_new = decay * slow + (1.0 - decay) * fast
        h_new = gate * h_new + (1.0 - gate) * h
        return h_new


class LiquidNeuralNetwork(nn.Module):
    """Multi-layer Liquid Neural Network using CfC cells.

    Args:
        cfg: LiquidConfig.
    """

    def __init__(self, cfg: LiquidConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.cells = nn.ModuleList()
        for i in range(cfg.num_layers):
            in_sz = cfg.input_size if i == 0 else cfg.hidden_size
            self.cells.append(CfCCell(in_sz, cfg.hidden_size))

        self.output_layer = nn.Linear(cfg.hidden_size, cfg.output_size)

    def forward(
        self,
        x: Tensor,
        h0: Optional[Tensor] = None,
        dt: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Run the liquid network over a sequence.

        Args:
            x: (batch, seq_len, input_size) input sequence.
            h0: Optional (num_layers, batch, hidden_size) initial state.
            dt: Optional (batch, seq_len, 1) per-step time deltas for
                irregularly-sampled data.

        Returns:
            Tuple of (outputs, final_hidden):
                - outputs: (batch, seq_len, output_size)
                - final_hidden: (num_layers, batch, hidden_size)
        """
        batch, seq_len, _ = x.shape
        device = x.device

        if h0 is None:
            h = [
                torch.zeros(batch, self.cfg.hidden_size, device=device)
                for _ in range(self.cfg.num_layers)
            ]
        else:
            h = [h0[i] for i in range(self.cfg.num_layers)]

        outputs = []
        for t in range(seq_len):
            xt = x[:, t, :]
            dt_t = dt[:, t, :] if dt is not None else None
            for layer_idx, cell in enumerate(self.cells):
                h[layer_idx] = cell(xt, h[layer_idx], dt_t)
                xt = h[layer_idx]
            outputs.append(self.output_layer(xt))

        outputs_tensor = torch.stack(outputs, dim=1)
        final_hidden = torch.stack(h, dim=0)
        return outputs_tensor, final_hidden
