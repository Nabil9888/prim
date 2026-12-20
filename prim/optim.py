"""Optimizer and gradient utilities (plain NumPy, no deep-learning framework)."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .nn import Param


class AdamW:
    """Adam with decoupled weight decay (applied only to matrices, not vectors)."""

    def __init__(
        self,
        params: Iterable[Param],
        *,
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.02,
    ) -> None:
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self, lr: float | None = None, weight_decay: float | None = None) -> None:
        self.t += 1
        lr = self.lr if lr is None else lr
        weight_decay = self.weight_decay if weight_decay is None else weight_decay
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t

        for i, param in enumerate(self.params):
            grad = param.grad
            m = self.m[i]
            v = self.v[i]
            m *= self.beta1
            m += (1.0 - self.beta1) * grad
            v *= self.beta2
            v += (1.0 - self.beta2) * (grad * grad)

            m_hat = m / bc1
            v_hat = v / bc2
            # Decay matrices only. LayerNorm weights and all biases are 1-D.
            if weight_decay and param.data.ndim >= 2:
                param.data -= lr * weight_decay * param.data
            param.data -= lr * m_hat / (np.sqrt(v_hat) + self.eps)


def clip_grad_norm(params: Iterable[Param], max_norm: float) -> float:
    """Scale all gradients in place so their global L2 norm is at most max_norm."""
    params = list(params)
    total_sq = 0.0
    for param in params:
        total_sq += float(np.sum(param.grad.astype(np.float64) ** 2))
    total_norm = total_sq**0.5
    if max_norm > 0.0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for param in params:
            param.grad *= scale
    return total_norm
