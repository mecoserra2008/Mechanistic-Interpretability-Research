"""Policy distillation to soft decision trees.

For regulatory and auditability reasons, it's often necessary to
distill a trained NN into a more interpretable model such as a
decision tree. Soft decision trees (Frosst & Hinton 2017) are
differentiable approximations of decision trees where each internal
node makes a soft routing decision via a sigmoid gate. They can be
trained to match the NN's outputs, yielding a model that:

- Can be inspected leaf-by-leaf
- Produces the same trading decisions as the NN (approximately)
- Can be converted to hard rules via thresholding

Architecture:
    Each internal node has a learnable weight vector w and bias b.
    The routing probability is sigma(w . x + b).
    Leaves are learnable output vectors.
    Output = weighted sum over leaves along all paths.

Reference:
    Frosst & Hinton, "Distilling a Neural Network Into a Soft Decision
    Tree" (2017) - https://arxiv.org/abs/1711.09784
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class SoftDecisionTree(nn.Module):
    """Differentiable soft decision tree.

    Args:
        input_size: Input feature dimension.
        output_size: Output dimension (usually 1 or num classes).
        depth: Tree depth. n_leaves = 2^depth.
        temperature: Sigmoid temperature (lower = sharper decisions).
    """

    def __init__(
        self,
        input_size: int,
        output_size: int = 1,
        depth: int = 3,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.depth = depth
        self.temperature = temperature

        n_internal = 2 ** depth - 1
        n_leaves = 2 ** depth

        self.inner_weights = nn.Parameter(
            torch.randn(n_internal, input_size) * 0.1,
        )
        self.inner_biases = nn.Parameter(torch.zeros(n_internal))
        self.leaf_values = nn.Parameter(
            torch.randn(n_leaves, output_size) * 0.1,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass with soft routing.

        Args:
            x: (batch, input_size) input.

        Returns:
            (batch, output_size) output.
        """
        batch = x.size(0)
        # Compute routing probabilities for all internal nodes
        routing = torch.sigmoid(
            (x @ self.inner_weights.T + self.inner_biases) / self.temperature,
        )  # (batch, n_internal)

        # Traverse the tree computing path probabilities to each leaf
        # Level-by-level, starting from root
        paths = torch.ones(batch, 1, device=x.device)  # (batch, current_level_size)
        node_idx = 0
        for level in range(self.depth):
            n_at_level = 2 ** level
            level_routing = routing[:, node_idx : node_idx + n_at_level]
            # Left children: paths * routing
            left = paths * level_routing
            # Right children: paths * (1 - routing)
            right = paths * (1.0 - level_routing)
            paths = torch.cat([left, right], dim=-1)
            node_idx += n_at_level

        # paths has shape (batch, n_leaves) with probabilities summing to 1
        # Output is a convex combination of leaf values
        output = paths @ self.leaf_values
        return output

    def hard_predict(self, x: Tensor) -> Tensor:
        """Make hard (argmax-routed) predictions for interpretability.

        Args:
            x: (batch, input_size) input.

        Returns:
            (batch, output_size) hard predictions.
        """
        batch = x.size(0)
        routing = (x @ self.inner_weights.T + self.inner_biases) > 0
        leaf_idx = torch.zeros(batch, dtype=torch.long, device=x.device)
        node_idx = 0
        for level in range(self.depth):
            at_level = routing[
                torch.arange(batch),
                node_idx + leaf_idx,
            ]  # (batch,)
            leaf_idx = 2 * leaf_idx + (1 - at_level.long())
            node_idx += 2 ** level
        return self.leaf_values[leaf_idx]


class PolicyDistiller:
    """Distill a trained NN policy into a soft decision tree.

    Args:
        teacher: Trained NN model.
        student: SoftDecisionTree to train.
        lr: Student learning rate.
    """

    def __init__(
        self,
        teacher: nn.Module,
        student: SoftDecisionTree,
        lr: float = 1e-2,
    ) -> None:
        self.teacher = teacher
        self.student = student
        self.optimizer = torch.optim.Adam(
            self.student.parameters(), lr=lr,
        )

    def distill(
        self,
        x: Tensor,
        n_epochs: int = 100,
    ) -> List[float]:
        """Train the student to match teacher outputs.

        Args:
            x: (n, input_size) input distribution to distill on.
            n_epochs: Number of distillation epochs.

        Returns:
            List of per-epoch losses.
        """
        self.teacher.eval()
        with torch.no_grad():
            teacher_out = self.teacher(x)
        if not torch.is_tensor(teacher_out):
            teacher_out = teacher_out[0]

        losses = []
        for _ in range(n_epochs):
            self.optimizer.zero_grad()
            student_out = self.student(x)
            loss = F.mse_loss(student_out, teacher_out)
            loss.backward()
            self.optimizer.step()
            losses.append(loss.item())
        return losses

    @torch.no_grad()
    def fidelity(self, x: Tensor) -> float:
        """Measure how close the distilled student is to the teacher.

        Args:
            x: Evaluation inputs.

        Returns:
            R^2 score of student predictions w.r.t. teacher outputs.
        """
        self.teacher.eval()
        self.student.eval()
        teacher_out = self.teacher(x)
        if not torch.is_tensor(teacher_out):
            teacher_out = teacher_out[0]
        student_out = self.student(x)

        ss_res = (teacher_out - student_out).pow(2).sum().item()
        ss_tot = (teacher_out - teacher_out.mean()).pow(2).sum().item()
        return 1.0 - ss_res / (ss_tot + 1e-8)
