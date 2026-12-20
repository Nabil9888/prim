"""Small neural-network building blocks with hand-written backward passes.

Only NumPy is used, and only for array math (matrix multiply, exp, tanh,
sums, and similar). There is no autograd engine here: every layer below
states its own forward pass and its own analytic backward pass.
"""

from __future__ import annotations

import math
from typing import Iterator

import numpy as np


class Param:
    """A trainable float32 array and its gradient."""

    def __init__(self, data: np.ndarray) -> None:
        self.data = np.asarray(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data)

    def zero_grad(self) -> None:
        self.grad.fill(0.0)


class Module:
    """Base class that finds parameters and switches training mode."""

    training = True

    def children(self) -> Iterator["Module"]:
        for value in self.__dict__.values():
            if isinstance(value, Module):
                yield value
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Module):
                        yield item

    def train(self, mode: bool = True) -> "Module":
        """Set training mode on this module and all children (dropout on/off)."""
        self.training = mode
        for child in self.children():
            child.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Param]]:
        for attr, value in self.__dict__.items():
            name = prefix + attr
            if isinstance(value, Param):
                yield name, value
            elif isinstance(value, Module):
                yield from value.named_parameters(name + ".")
            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    item_name = f"{name}.{index}"
                    if isinstance(item, Param):
                        yield item_name, item
                    elif isinstance(item, Module):
                        yield from item.named_parameters(item_name + ".")

    def parameters(self) -> list[Param]:
        return [param for _, param in self.named_parameters()]

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.zero_grad()

    def num_parameters(self) -> int:
        return sum(param.data.size for param in self.parameters())


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def causal_mask(length: int) -> np.ndarray:
    """Return a (length, length) boolean mask. True means 'may attend'."""
    if length < 1:
        raise ValueError("length must be positive")
    return np.tril(np.ones((length, length), dtype=bool))


class Dropout(Module):
    """Inverted dropout. It is the identity in eval mode or when p == 0."""

    def __init__(self, p: float, rng: np.random.Generator) -> None:
        if not (0.0 <= p < 1.0):
            raise ValueError("dropout probability must be in [0, 1)")
        self.p = float(p)
        self.rng = rng
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            self._mask = None
            return x
        keep = 1.0 - self.p
        self._mask = (self.rng.random(x.shape) < keep).astype(np.float32) / keep
        return x * self._mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._mask is None:
            return dout
        return dout * self._mask


class Linear(Module):
    """y = x @ W (+ b). The weight is stored as (in_features, out_features)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator,
        *,
        bias: bool = True,
        std: float = 0.02,
    ) -> None:
        self.W = Param(rng.normal(0.0, std, size=(in_features, out_features)))
        self.b = Param(np.zeros(out_features)) if bias else None
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        out = x @ self.W.data
        if self.b is not None:
            out = out + self.b.data
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._x is None:
            raise RuntimeError("backward called before forward")
        x2 = self._x.reshape(-1, self._x.shape[-1])
        dout2 = dout.reshape(-1, dout.shape[-1])
        self.W.grad += x2.T @ dout2
        if self.b is not None:
            self.b.grad += dout2.sum(axis=0)
        return dout @ self.W.data.T


class LayerNorm(Module):
    """Layer normalization over the last axis, with a learned scale and shift."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        self.weight = Param(np.ones(dim))
        self.bias = Param(np.zeros(dim))
        self.eps = eps
        self._xhat: np.ndarray | None = None
        self._inv_std: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        centered = x - mean
        var = (centered * centered).mean(axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        xhat = centered * inv_std
        self._xhat = xhat
        self._inv_std = inv_std
        return xhat * self.weight.data + self.bias.data

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._xhat is None or self._inv_std is None:
            raise RuntimeError("backward called before forward")
        xhat = self._xhat
        axes = tuple(range(dout.ndim - 1))
        self.weight.grad += (dout * xhat).sum(axis=axes)
        self.bias.grad += dout.sum(axis=axes)

        dxhat = dout * self.weight.data
        dim = dout.shape[-1]
        # Closed form for the backward pass through normalization.
        dx = self._inv_std * (
            dxhat
            - dxhat.mean(axis=-1, keepdims=True)
            - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
        )
        return dx


_GELU_C = math.sqrt(2.0 / math.pi)
_GELU_A = 0.044715


def gelu(x: np.ndarray) -> np.ndarray:
    """GELU using the tanh approximation."""
    return 0.5 * x * (1.0 + np.tanh(_GELU_C * (x + _GELU_A * x * x * x)))


def gelu_backward(x: np.ndarray, dout: np.ndarray) -> np.ndarray:
    """Gradient of the tanh-approximated GELU."""
    x2 = x * x
    inner = _GELU_C * (x + _GELU_A * x * x2)
    tanh_inner = np.tanh(inner)
    d_inner = _GELU_C * (1.0 + 3.0 * _GELU_A * x2)
    derivative = 0.5 * (1.0 + tanh_inner) + 0.5 * x * (1.0 - tanh_inner * tanh_inner) * d_inner
    return dout * derivative


class CausalSelfAttention(Module):
    """Multi-head self-attention with a causal mask."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: np.random.Generator,
        *,
        init_std: float = 0.02,
        proj_std: float = 0.02,
        dropout: float = 0.0,
        dropout_rng: np.random.Generator | None = None,
    ) -> None:
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.w_q = Linear(d_model, d_model, rng, bias=False, std=init_std)
        self.w_k = Linear(d_model, d_model, rng, bias=False, std=init_std)
        self.w_v = Linear(d_model, d_model, rng, bias=False, std=init_std)
        self.w_o = Linear(d_model, d_model, rng, bias=False, std=proj_std)
        self.attn_dropout = Dropout(
            dropout, dropout_rng if dropout_rng is not None else np.random.default_rng(0)
        )
        self._cache: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        ) = None

    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

    def _merge_heads(self, x: np.ndarray) -> np.ndarray:
        batch, _, length, _ = x.shape
        return x.transpose(0, 2, 1, 3).reshape(batch, length, self.d_model)

    def forward(self, x: np.ndarray) -> np.ndarray:
        batch, length, _ = x.shape
        q = self._split_heads(self.w_q.forward(x))
        k = self._split_heads(self.w_k.forward(x))
        v = self._split_heads(self.w_v.forward(x))

        scores = (q @ k.swapaxes(-1, -2)) * self.scale
        mask = causal_mask(length)
        # Future positions get -inf, so their softmax weight is exactly zero.
        scores = np.where(mask, scores, -np.inf)
        probs = softmax(scores, axis=-1)
        dropped = self.attn_dropout.forward(probs)
        context = self._merge_heads(dropped @ v)
        out = self.w_o.forward(context)
        self._cache = (q, k, v, probs, dropped)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("backward called before forward")
        q, k, v, probs, dropped = self._cache

        dcontext = self._split_heads(self.w_o.backward(dout))
        ddropped = dcontext @ v.swapaxes(-1, -2)
        dv = dropped.swapaxes(-1, -2) @ dcontext
        dprobs = self.attn_dropout.backward(ddropped)

        # Backward through softmax. Future weights are zero, so future
        # score gradients are zero as well.
        dot = (dprobs * probs).sum(axis=-1, keepdims=True)
        dscores = probs * (dprobs - dot) * self.scale

        dq = dscores @ k
        dk = dscores.swapaxes(-1, -2) @ q

        dx = self.w_q.backward(self._merge_heads(dq))
        dx += self.w_k.backward(self._merge_heads(dk))
        dx += self.w_v.backward(self._merge_heads(dv))
        return dx


class MLP(Module):
    """Position-wise feed-forward network: Linear -> GELU -> Linear."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        rng: np.random.Generator,
        *,
        init_std: float = 0.02,
        proj_std: float = 0.02,
        dropout: float = 0.0,
        dropout_rng: np.random.Generator | None = None,
    ) -> None:
        self.fc1 = Linear(d_model, d_ff, rng, bias=True, std=init_std)
        self.fc2 = Linear(d_ff, d_model, rng, bias=True, std=proj_std)
        self.hidden_dropout = Dropout(
            dropout, dropout_rng if dropout_rng is not None else np.random.default_rng(0)
        )
        self._pre_gelu: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        hidden = self.fc1.forward(x)
        self._pre_gelu = hidden
        dropped = self.hidden_dropout.forward(gelu(hidden))
        return self.fc2.forward(dropped)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._pre_gelu is None:
            raise RuntimeError("backward called before forward")
        dhidden = self.hidden_dropout.backward(self.fc2.backward(dout))
        dpre = gelu_backward(self._pre_gelu, dhidden)
        return self.fc1.backward(dpre)


class TransformerBlock(Module):
    """Pre-normalization decoder block: causal attention, then MLP."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        rng: np.random.Generator,
        *,
        init_std: float = 0.02,
        residual_std: float = 0.02,
        dropout: float = 0.0,
        dropout_rng: np.random.Generator | None = None,
    ) -> None:
        drop_rng = dropout_rng if dropout_rng is not None else np.random.default_rng(0)
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model,
            n_heads,
            rng,
            init_std=init_std,
            proj_std=residual_std,
            dropout=dropout,
            dropout_rng=drop_rng,
        )
        self.ln2 = LayerNorm(d_model)
        self.mlp = MLP(
            d_model,
            d_ff,
            rng,
            init_std=init_std,
            proj_std=residual_std,
            dropout=dropout,
            dropout_rng=drop_rng,
        )
        self.resid_attn_dropout = Dropout(dropout, drop_rng)
        self.resid_mlp_dropout = Dropout(dropout, drop_rng)

    def forward(self, x: np.ndarray) -> np.ndarray:
        attn_out = self.attn.forward(self.ln1.forward(x))
        x = x + self.resid_attn_dropout.forward(attn_out)
        mlp_out = self.mlp.forward(self.ln2.forward(x))
        x = x + self.resid_mlp_dropout.forward(mlp_out)
        return x

    def backward(self, dout: np.ndarray) -> np.ndarray:
        dmlp = self.resid_mlp_dropout.backward(dout)
        dln2 = self.mlp.backward(dmlp)
        dx = dout + self.ln2.backward(dln2)

        dattn = self.resid_attn_dropout.backward(dx)
        dln1 = self.attn.backward(dattn)
        dx = dx + self.ln1.backward(dln1)
        return dx


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean next-token cross entropy and its gradient with respect to logits.

    logits has shape (batch, length, vocab); targets has shape (batch, length).
    """
    targets = np.asarray(targets, dtype=np.int64)
    if logits.ndim != 3:
        raise ValueError("logits must have shape (batch, length, vocab)")
    if targets.shape != logits.shape[:2]:
        raise ValueError("targets shape must match the first two logit dimensions")

    batch, length, vocab = logits.shape
    flat_logits = logits.reshape(-1, vocab)
    flat_targets = targets.reshape(-1)
    rows = np.arange(flat_targets.size)

    max_logits = flat_logits.max(axis=1, keepdims=True)
    shifted = flat_logits - max_logits
    log_normalizer = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    log_probs = shifted - log_normalizer

    loss = -log_probs[rows, flat_targets].mean()
    dlogits = np.exp(log_probs)
    dlogits[rows, flat_targets] -= 1.0
    dlogits /= flat_targets.size
    return float(loss), dlogits.reshape(batch, length, vocab)
