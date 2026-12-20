"""Prim language model: embeddings, transformer blocks, and tied output head."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .nn import Dropout, Module, Param, TransformerBlock


@dataclass
class ModelConfig:
    """Shape of the model. Saved in every checkpoint."""

    vocab_size: int
    context_size: int = 128
    d_model: int = 64
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 192
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if self.context_size < 1:
            raise ValueError("context_size must be positive")
        if self.d_model < 1 or self.n_layers < 1 or self.n_heads < 1 or self.d_ff < 1:
            raise ValueError("model dimensions must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        return cls(**data)


class PrimLM(Module):
    """A small decoder-only transformer.

    Token and learned positional embeddings feed a stack of pre-norm blocks.
    A final LayerNorm is followed by a linear output head tied to the token
    embedding matrix. The model returns raw logits; the loss is computed by
    cross_entropy() in prim.nn.
    """

    def __init__(self, config: ModelConfig, seed: int = 1337) -> None:
        self.config = config
        rng = np.random.default_rng(seed)
        # Dropout uses a separate random stream so changing dropout does not
        # change the initial weights.
        dropout_rng = np.random.default_rng(seed + 1_000_003)

        # GPT-2 style: smaller standard deviation on residual output weights.
        init_std = 0.02
        residual_std = init_std / math.sqrt(2.0 * config.n_layers)

        self.token_embedding = Param(
            rng.normal(0.0, init_std, size=(config.vocab_size, config.d_model))
        )
        self.position_embedding = Param(
            rng.normal(0.0, init_std, size=(config.context_size, config.d_model))
        )
        self.embed_dropout = Dropout(config.dropout, dropout_rng)
        self.blocks = [
            TransformerBlock(
                config.d_model,
                config.n_heads,
                config.d_ff,
                rng,
                init_std=init_std,
                residual_std=residual_std,
                dropout=config.dropout,
                dropout_rng=dropout_rng,
            )
            for _ in range(config.n_layers)
        ]
        self.ln_f = _FinalNorm(config.d_model)

        self._idx: np.ndarray | None = None
        self._length: int | None = None
        self._final_hidden: np.ndarray | None = None

    def forward(self, idx: np.ndarray) -> np.ndarray:
        """Map integer token ids of shape (batch, length) to logits (batch, length, vocab)."""
        idx = np.asarray(idx, dtype=np.int64)
        if idx.ndim != 2:
            raise ValueError("idx must have shape (batch, length)")
        batch, length = idx.shape
        if length < 1:
            raise ValueError("length must be positive")
        if length > self.config.context_size:
            raise ValueError(
                f"sequence length {length} is longer than context_size "
                f"{self.config.context_size}"
            )
        if idx.min() < 0 or idx.max() >= self.config.vocab_size:
            raise ValueError("token id is outside the model vocabulary")

        x = (
            self.token_embedding.data[idx]
            + self.position_embedding.data[None, :length, :]
        )
        x = self.embed_dropout.forward(x)
        for block in self.blocks:
            x = block.forward(x)

        hidden = self.ln_f.forward(x)
        # Tied output head: logits = hidden @ token_embedding.T
        logits = hidden @ self.token_embedding.data.T

        self._idx = idx
        self._length = length
        self._final_hidden = hidden
        return logits

    def backward(self, dlogits: np.ndarray) -> None:
        """Accumulate parameter gradients given d(loss)/d(logits)."""
        if self._idx is None or self._length is None or self._final_hidden is None:
            raise RuntimeError("backward called before forward")
        hidden = self._final_hidden
        batch, length, d_model = hidden.shape
        vocab = self.config.vocab_size
        if dlogits.shape != (batch, length, vocab):
            raise ValueError("dlogits shape does not match the forward logits")

        hidden_flat = hidden.reshape(-1, d_model)
        dlogits_flat = dlogits.reshape(-1, vocab)

        # Output head, tied to the token embedding matrix.
        self.token_embedding.grad += dlogits_flat.T @ hidden_flat
        dhidden = (dlogits_flat @ self.token_embedding.data).reshape(
            batch, length, d_model
        )

        dx = self.ln_f.backward(dhidden)
        for block in reversed(self.blocks):
            dx = block.backward(dx)
        dx = self.embed_dropout.backward(dx)

        # Input embeddings.
        self.position_embedding.grad[:length] += dx.sum(axis=0)
        np.add.at(self.token_embedding.grad, self._idx, dx)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {name: param.data.copy() for name, param in self.named_parameters()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        params = dict(self.named_parameters())
        missing = sorted(set(params) - set(state))
        unexpected = sorted(set(state) - set(params))
        if missing or unexpected:
            raise ValueError(
                f"checkpoint parameter mismatch (missing={missing}, unexpected={unexpected})"
            )
        for name, param in params.items():
            value = np.asarray(state[name], dtype=np.float32)
            if value.shape != param.data.shape:
                raise ValueError(
                    f"parameter {name!r} has shape {value.shape}, expected {param.data.shape}"
                )
            param.data[...] = value


class _FinalNorm(Module):
    """Wrapper so the final LayerNorm has a clear checkpoint name (ln_f.*)."""

    def __init__(self, dim: int) -> None:
        from .nn import LayerNorm

        self.layer = LayerNorm(dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.layer.forward(x)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return self.layer.backward(dout)
