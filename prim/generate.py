"""Autoregressive sampling: temperature, top-k, and optional stop text."""

from __future__ import annotations

import numpy as np

from .model import PrimLM
from .tokenizer import BPETokenizer


def sample_next_token(
    logits: np.ndarray,
    *,
    temperature: float,
    top_k: int,
    rng: np.random.Generator,
) -> int:
    """Pick one token id from logits using temperature and top-k filtering."""
    if temperature < 0:
        raise ValueError("temperature must be zero or positive")
    if top_k < 0:
        raise ValueError("top_k must be zero (disabled) or positive")

    scores = np.asarray(logits, dtype=np.float64)
    if temperature == 0.0:
        return int(np.argmax(scores))

    scores = scores / temperature
    if top_k > 0 and top_k < scores.size:
        # Keep exactly the k largest scores; all other tokens get probability 0.
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        filtered = np.full_like(scores, -np.inf)
        filtered[top_indices] = scores[top_indices]
        scores = filtered

    scores -= scores.max()
    probs = np.exp(scores)
    probs /= probs.sum()
    return int(rng.choice(scores.size, p=probs))


def generate(
    model: PrimLM,
    tokenizer: BPETokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_k: int = 40,
    stop: str | None = "\n\n",
    seed: int | None = 1337,
    rng: np.random.Generator | None = None,
) -> str:
    """Generate new text after prompt. This returns only the completion.

    The prompt must encode to at least one token. If stop is set and appears in
    the decoded completion, generation ends and the completion is cut before
    the stop text. temperature=0 means greedy decoding; top_k=0 disables top-k.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if temperature < 0:
        raise ValueError("temperature must be zero or positive")
    if top_k < 0:
        raise ValueError("top_k must be zero (disabled) or positive")

    model.eval()  # disable dropout; sampling is deterministic given the seed
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("prompt is empty")
    if rng is None:
        rng = np.random.default_rng(seed)

    context_size = model.config.context_size
    generated: list[int] = []

    for _ in range(max_new_tokens):
        window = (prompt_ids + generated)[-context_size:]
        x = np.asarray([window], dtype=np.int64)
        logits = model.forward(x)[0, -1]
        next_id = sample_next_token(
            logits, temperature=temperature, top_k=top_k, rng=rng
        )
        generated.append(next_id)
        if stop:
            # Check the full completion so a stop string can span tokens.
            if stop in tokenizer.decode(generated):
                break

    completion = tokenizer.decode(generated)
    if stop:
        cut = completion.find(stop)
        if cut != -1:
            completion = completion[:cut]
    return completion
