"""A byte-level BPE tokenizer trained from scratch on the bundled corpus.

Text is first split into small chunks (words with optional leading spaces,
numbers, punctuation, whitespace) with a byte regex. Each chunk starts as
UTF-8 bytes. Training repeatedly finds the most frequent adjacent pair of
symbols across the corpus and merges it into a new symbol. There are no
unknown tokens: every string can fall back to its UTF-8 bytes.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

BASE_VOCAB_SIZE = 256

# Keep a leading space attached to the following word. Newlines and runs of
# whitespace are their own chunks, so merges never cross a chunk boundary.
_PRETOKEN_RE = re.compile(rb" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


def _merge_pair(sequence: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace left-to-right non-overlapping occurrences of pair with new_id."""
    first, second = pair
    merged: list[int] = []
    i = 0
    n = len(sequence)
    while i < n:
        if i + 1 < n and sequence[i] == first and sequence[i + 1] == second:
            merged.append(new_id)
            i += 2
        else:
            merged.append(sequence[i])
            i += 1
    return merged


class BPETokenizer:
    """Byte-level byte-pair-encoding tokenizer with a learned merge table."""

    def __init__(self, merges: Iterable[tuple[int, int]] = ()) -> None:
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self._ranks: dict[tuple[int, int], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._vocab: dict[int, bytes] = {i: bytes([i]) for i in range(BASE_VOCAB_SIZE)}
        for rank, (first, second) in enumerate(self.merges):
            new_id = BASE_VOCAB_SIZE + rank
            if first not in self._vocab or second not in self._vocab:
                raise ValueError(
                    f"merge {rank} refers to a symbol that does not exist yet"
                )
            self._vocab[new_id] = self._vocab[first] + self._vocab[second]
        self._decode_table = tuple(
            self._vocab[i] for i in range(len(self._vocab))
        )

    @property
    def vocab_size(self) -> int:
        return BASE_VOCAB_SIZE + len(self.merges)

    @classmethod
    def train(cls, text: str, vocab_size: int = 384, verbose: bool = False) -> "BPETokenizer":
        """Learn merges from text until the vocabulary reaches vocab_size."""
        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be at least {BASE_VOCAB_SIZE}")
        if not text:
            raise ValueError("cannot train a tokenizer on empty text")

        pieces = _PRETOKEN_RE.findall(text.encode("utf-8"))
        frequencies = Counter(pieces)
        sequences = [list(piece) for piece in frequencies]
        counts = list(frequencies.values())
        merges: list[tuple[int, int]] = []

        for index in range(vocab_size - BASE_VOCAB_SIZE):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for sequence, frequency in zip(sequences, counts):
                for i in range(len(sequence) - 1):
                    pair_counts[(sequence[i], sequence[i + 1])] += frequency
            if not pair_counts:
                break

            # Most frequent pair; ties go to the lexicographically smallest
            # pair so training is deterministic across Python versions.
            pair, frequency = max(
                pair_counts.items(), key=lambda item: (item[1], -item[0][0], -item[0][1])
            )
            new_id = BASE_VOCAB_SIZE + index
            merges.append(pair)
            sequences = [
                _merge_pair(sequence, pair, new_id) for sequence in sequences
            ]
            if verbose and ((index + 1) % 32 == 0 or index == 0):
                first, second = pair
                print(
                    f"merge {index + 1:3d}: {first}+{second} -> {new_id} "
                    f"(count {frequency})"
                )

        return cls(merges)

    def encode(self, text: str) -> list[int]:
        """Encode text to a list of token ids."""
        ids: list[int] = []
        for piece in _PRETOKEN_RE.findall(text.encode("utf-8")):
            parts = list(piece)
            while len(parts) >= 2:
                best_rank: int | None = None
                best_pair: tuple[int, int] | None = None
                for i in range(len(parts) - 1):
                    pair = (parts[i], parts[i + 1])
                    rank = self._ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair
                if best_rank is None or best_pair is None:
                    break
                parts = _merge_pair(parts, best_pair, BASE_VOCAB_SIZE + best_rank)
            ids.extend(parts)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        """Decode token ids back to text. Invalid UTF-8 bytes become U+FFFD."""
        chunks: list[bytes] = []
        for raw_id in ids:
            token_id = int(raw_id)
            if token_id < 0 or token_id >= len(self._decode_table):
                raise ValueError(f"token id {token_id} is outside the vocabulary")
            chunks.append(self._decode_table[token_id])
        return b"".join(chunks).decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {
            "type": "byte_bpe",
            "version": 1,
            "base_vocab_size": BASE_VOCAB_SIZE,
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BPETokenizer":
        if data.get("type") != "byte_bpe" or data.get("version") != 1:
            raise ValueError("unsupported tokenizer format")
        if data.get("base_vocab_size") != BASE_VOCAB_SIZE:
            raise ValueError("unsupported tokenizer base vocabulary size")
        tokenizer = cls([(int(a), int(b)) for a, b in data["merges"]])
        if data.get("vocab_size", tokenizer.vocab_size) != tokenizer.vocab_size:
            raise ValueError("tokenizer vocab_size does not match its merges")
        return tokenizer
