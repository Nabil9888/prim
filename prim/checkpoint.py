"""Checkpoint save and load. One compressed .npz holds weights, config, and tokenizer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .model import ModelConfig, PrimLM
from .tokenizer import BPETokenizer

FORMAT = "prim-checkpoint-v1"
_PARAM_PREFIX = "param__"


def save_checkpoint(
    path: str | Path,
    model: PrimLM,
    tokenizer: BPETokenizer,
    *,
    step: int = 0,
    losses: dict | None = None,
) -> Path:
    path = Path(path)
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("tokenizer vocabulary and model vocabulary do not match")
    path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "format": FORMAT,
        "model_config": model.config.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "step": int(step),
        "losses": losses or {},
    }
    arrays: dict[str, np.ndarray] = {
        "metadata": np.array(json.dumps(metadata, separators=(",", ":")))
    }
    for name, param in model.named_parameters():
        arrays[_PARAM_PREFIX + name] = param.data.astype(np.float32, copy=False)
    np.savez_compressed(path, **arrays)
    return path


def load_checkpoint(path: str | Path) -> dict:
    """Load a checkpoint and rebuild the model and tokenizer.

    Returns a dict with keys: model, tokenizer, config, step, losses.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        if "metadata" not in archive.files:
            raise ValueError("not a Prim checkpoint: missing metadata")
        metadata = json.loads(str(archive["metadata"].item()))
        if metadata.get("format") != FORMAT:
            raise ValueError(f"unsupported checkpoint format: {metadata.get('format')!r}")

        tokenizer = BPETokenizer.from_dict(metadata["tokenizer"])
        config = ModelConfig.from_dict(metadata["model_config"])
        if config.vocab_size != tokenizer.vocab_size:
            raise ValueError("checkpoint model and tokenizer vocabularies do not match")
        model = PrimLM(config, seed=0)

        expected = {_PARAM_PREFIX + name for name, _ in model.named_parameters()}
        present = {key for key in archive.files if key.startswith(_PARAM_PREFIX)}
        if expected != present:
            raise ValueError("checkpoint parameter set does not match the model")
        state = {
            key[len(_PARAM_PREFIX) :]: archive[key] for key in present
        }
        model.load_state_dict(state)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "config": config,
        "step": int(metadata.get("step", 0)),
        "losses": metadata.get("losses", {}),
    }
