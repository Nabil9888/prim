"""Prim: a tiny decoder-only transformer language model built from scratch."""

from .model import ModelConfig, PrimLM
from .tokenizer import BPETokenizer

__all__ = ["BPETokenizer", "ModelConfig", "PrimLM"]
__version__ = "0.1.0"
