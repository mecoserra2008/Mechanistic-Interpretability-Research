"""Meta-learning for few-shot regime adaptation.

When the market enters a new regime, you often have very few samples
from that regime before you must start trading. Meta-learning algorithms
like MAML and Reptile train a model so that it can be *fine-tuned
with a few gradient steps* to any task in a distribution of tasks.

For trading, the "tasks" are different historical market regimes, and
the few-shot adaptation is the early samples from a new regime.

Algorithms:
- **MAML**: train for second-order meta-gradients through the inner
  loop. Expensive but gives the tightest meta-learning signal.
- **Reptile**: first-order approximation - just move the meta-weights
  toward the fine-tuned weights. Much cheaper, similar performance.

References:
    Finn, Abbeel, Levine, "Model-Agnostic Meta-Learning" (ICML 2017)
    https://arxiv.org/abs/1703.03400
    Nichol, Achiam, Schulman, "On First-Order Meta-Learning Algorithms"
    (2018) - https://arxiv.org/abs/1803.02999
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class MetaLearningConfig:
    """Configuration for MAML / Reptile.

    Attributes:
        inner_lr: Learning rate for task-specific adaptation.
        meta_lr: Learning rate for meta-updates.
        n_inner_steps: Gradient steps per inner task.
        reptile_epsilon: Reptile step size toward adapted weights.
    """

    inner_lr: float = 1e-2
    meta_lr: float = 1e-3
    n_inner_steps: int = 5
    reptile_epsilon: float = 0.1


class MAML:
    """Model-Agnostic Meta-Learning trainer.

    Uses second-order gradients to train a model whose initialization
    is close to an optimum for every task after a few gradient steps.

    Args:
        model: Base model to meta-train.
        cfg: MetaLearningConfig.
        loss_fn: Task loss function.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: MetaLearningConfig,
        loss_fn: Callable[[Tensor, Tensor], Tensor],
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.loss_fn = loss_fn
        self.meta_optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.meta_lr,
        )

    def _inner_loop(
        self,
        support_x: Tensor,
        support_y: Tensor,
    ) -> List[Tensor]:
        """Adapt the model to a support set and return fine-tuned params.

        Implements MAML's first-order or full second-order update by
        manually computing gradients and returning new parameter
        tensors (so meta-gradients can flow through them).
        """
        params = list(self.model.parameters())
        adapted_params = [p.clone() for p in params]

        for _ in range(self.cfg.n_inner_steps):
            # Replace params temporarily (functional-style MAML)
            # For simplicity, we do a manual SGD step on the clones.
            # Real MAML would use torch.func.functional_call; we avoid
            # that dependency here.
            output = self.model(support_x)
            loss = self.loss_fn(output, support_y)
            grads = torch.autograd.grad(
                loss, params, create_graph=True, allow_unused=True,
            )
            new_adapted = []
            for p, g in zip(adapted_params, grads):
                if g is None:
                    new_adapted.append(p)
                else:
                    new_adapted.append(p - self.cfg.inner_lr * g)
            adapted_params = new_adapted

        return adapted_params

    def meta_step(
        self,
        tasks: List[Tuple[Tensor, Tensor, Tensor, Tensor]],
    ) -> float:
        """One meta-training step over a batch of tasks.

        Args:
            tasks: List of (support_x, support_y, query_x, query_y)
                tuples. Support is used for inner adaptation, query for
                the meta-loss.

        Returns:
            Average meta-loss across tasks.
        """
        self.meta_optimizer.zero_grad()

        total_query_loss = torch.zeros(1)
        for support_x, support_y, query_x, query_y in tasks:
            # Simple first-order MAML: adapt on support, evaluate on query
            # without keeping the full computation graph for speed.
            inner_model = deepcopy(self.model)
            inner_optimizer = torch.optim.SGD(
                inner_model.parameters(), lr=self.cfg.inner_lr,
            )
            for _ in range(self.cfg.n_inner_steps):
                inner_optimizer.zero_grad()
                loss = self.loss_fn(inner_model(support_x), support_y)
                loss.backward()
                inner_optimizer.step()

            query_loss = self.loss_fn(inner_model(query_x), query_y)

            # First-order gradient: differentiate w.r.t. inner params
            # and apply to the meta model. This is the FOMAML trick.
            inner_grads = torch.autograd.grad(
                query_loss, inner_model.parameters(), allow_unused=True,
            )
            for p_meta, g in zip(self.model.parameters(), inner_grads):
                if g is None:
                    continue
                if p_meta.grad is None:
                    p_meta.grad = g.detach().clone()
                else:
                    p_meta.grad += g.detach()

            total_query_loss = total_query_loss + query_loss.detach()

        self.meta_optimizer.step()
        return (total_query_loss / max(len(tasks), 1)).item()


class Reptile:
    """First-order Reptile meta-learning.

    Much simpler than MAML: fine-tune on each task, then move the
    meta-weights toward the fine-tuned weights by a small step.

    Args:
        model: Base model.
        cfg: MetaLearningConfig.
        loss_fn: Task loss function.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: MetaLearningConfig,
        loss_fn: Callable[[Tensor, Tensor], Tensor],
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.loss_fn = loss_fn

    def meta_step(
        self,
        tasks: List[Tuple[Tensor, Tensor]],
    ) -> float:
        """One Reptile meta-training step.

        Args:
            tasks: List of (x_task, y_task) tuples. Each task is
                fine-tuned on its own data and the meta-weights are
                moved toward the resulting weights.

        Returns:
            Average post-adaptation task loss.
        """
        old_params = [p.detach().clone() for p in self.model.parameters()]
        total_adapted = [
            torch.zeros_like(p) for p in self.model.parameters()
        ]
        total_loss = 0.0

        for x_task, y_task in tasks:
            # Reset to meta-params
            with torch.no_grad():
                for p, old in zip(self.model.parameters(), old_params):
                    p.copy_(old)

            # Inner SGD
            task_opt = torch.optim.SGD(
                self.model.parameters(), lr=self.cfg.inner_lr,
            )
            for _ in range(self.cfg.n_inner_steps):
                task_opt.zero_grad()
                loss = self.loss_fn(self.model(x_task), y_task)
                loss.backward()
                task_opt.step()

            total_loss += loss.item()

            for i, p in enumerate(self.model.parameters()):
                total_adapted[i] = total_adapted[i] + p.detach()

        # Reptile update
        n_tasks = len(tasks)
        with torch.no_grad():
            for i, (p, old) in enumerate(
                zip(self.model.parameters(), old_params),
            ):
                adapted_mean = total_adapted[i] / n_tasks
                p.copy_(
                    old + self.cfg.reptile_epsilon * (adapted_mean - old),
                )

        return total_loss / max(n_tasks, 1)
