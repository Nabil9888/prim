#!/usr/bin/env python3
"""Train Prim from scratch on a text corpus and save a checkpoint.

Everything is implemented in this repository: byte-level BPE tokenizer,
decoder-only transformer, analytic backpropagation, AdamW, and sampling-ready
checkpointing. NumPy is used only for array math.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

from prim.checkpoint import save_checkpoint
from prim.data import fixed_batches, sample_batch
from prim.model import ModelConfig, PrimLM
from prim.nn import cross_entropy
from prim.optim import AdamW, clip_grad_norm
from prim.tokenizer import BPETokenizer


def learning_rate(step: int, total_steps: int, warmup: int, max_lr: float, min_ratio: float) -> float:
    """Linear warmup followed by cosine decay to max_lr * min_ratio."""
    if warmup > 0 and step <= warmup:
        return max_lr * step / warmup
    if step >= total_steps:
        return max_lr * min_ratio
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return max_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def evaluate(model: PrimLM, batches: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Average loss on fixed batches with dropout turned off."""
    model.eval()
    total = 0.0
    try:
        for x, y in batches:
            loss, _ = cross_entropy(model.forward(x), y)
            total += loss
    finally:
        model.train()
    return total / len(batches)


class TrainingLog:
    """Print log lines and write the same lines to a file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w", encoding="utf-8")

    def line(self, text: str = "") -> None:
        print(text, flush=True)
        self.file.write(text + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Prim, a tiny from-scratch transformer LM.")
    parser.add_argument("--corpus", default="corpus/prim_corpus.txt", help="plain-text training corpus")
    parser.add_argument("--out", default="checkpoints/prim_small.npz", help="checkpoint path to write")
    parser.add_argument("--log", default="docs/training_log.txt", help="training log path")
    parser.add_argument("--vocab-size", type=int, default=384, help="BPE vocabulary size (min 256)")
    parser.add_argument("--steps", type=int, default=1800, help="optimizer steps")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context-size", type=int, default=128, help="maximum tokens per window")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.0, help="dropout probability during training")
    parser.add_argument("--lr", type=float, default=3e-3, help="peak learning rate")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.steps < 1:
        raise SystemExit("error: --steps must be positive")
    if not (0.0 < args.val_fraction < 0.5):
        raise SystemExit("error: --val-fraction must be between 0 and 0.5")
    if args.eval_every < 1 or args.eval_batches < 1:
        raise SystemExit("error: --eval-every and --eval-batches must be positive")
    if not (0.0 < args.min_lr_ratio <= 1.0):
        raise SystemExit("error: --min-lr-ratio must be in (0, 1]")
    if not (0.0 <= args.dropout < 1.0):
        raise SystemExit("error: --dropout must be in [0, 1)")

    corpus_path = Path(args.corpus)
    if not corpus_path.is_file():
        raise SystemExit(f"error: corpus not found: {corpus_path}")
    text = corpus_path.read_text(encoding="utf-8")

    # 1. Train the tokenizer on this corpus, then tokenize the whole corpus.
    tokenizer = BPETokenizer.train(text, vocab_size=args.vocab_size)
    tokens = np.asarray(tokenizer.encode(text), dtype=np.int64)
    split = int(tokens.size * (1.0 - args.val_fraction))
    if split < args.context_size + 1 or tokens.size - split < args.context_size + 1:
        raise SystemExit(
            "error: corpus is too small for the requested vocabulary, context size, and split"
        )
    train_tokens = tokens[:split]
    val_tokens = tokens[split:]

    # 2. Build the model.
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_size=args.context_size,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )
    model = PrimLM(config, seed=args.seed)
    model.train()
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    batches_rng = np.random.default_rng(args.seed + 1)
    val_batches = fixed_batches(
        val_tokens,
        batch_size=args.batch_size,
        context_size=args.context_size,
        num_batches=args.eval_batches,
        seed=args.seed + 2,
    )

    log = TrainingLog(args.log)
    start_time = time.perf_counter()
    try:
        log.line("Prim training log")
        log.line("==================")
        log.line(
            f"corpus: {corpus_path} ({len(text):,} characters, {tokens.size:,} tokens)"
        )
        log.line(
            f"tokenizer: byte-level BPE trained from scratch, vocab {tokenizer.vocab_size} "
            f"({len(tokenizer.merges)} merges)"
        )
        log.line(
            f"split: {train_tokens.size:,} train tokens / {val_tokens.size:,} validation tokens"
        )
        log.line(
            f"model: PrimLM vocab={config.vocab_size} context={config.context_size} "
            f"d_model={config.d_model} layers={config.n_layers} heads={config.n_heads} "
            f"d_ff={config.d_ff} dropout={config.dropout:g} "
            f"({model.num_parameters():,} parameters)"
        )
        log.line(
            f"optimizer: AdamW lr={args.lr:g} betas=(0.9, 0.95) weight_decay={args.weight_decay:g} "
            f"grad_clip={args.grad_clip:g}"
        )
        log.line(
            f"schedule: {args.warmup} warmup steps, cosine decay to {args.min_lr_ratio:g} x lr; "
            f"batch={args.batch_size}, steps={args.steps}, seed={args.seed}"
        )
        log.line(
            f"runtime: CPU, NumPy {np.__version__}, Python {platform.python_version()}"
        )
        log.line("")

        best_val = math.inf
        best_step = 0
        last_val = None
        last_train = None
        interval_loss = 0.0
        interval_count = 0
        last_report_time = start_time

        for step in range(1, args.steps + 1):
            lr = learning_rate(
                step, args.steps, args.warmup, args.lr, args.min_lr_ratio
            )
            x, y = sample_batch(
                train_tokens, args.batch_size, args.context_size, batches_rng
            )
            model.zero_grad()
            logits = model.forward(x)
            loss, dlogits = cross_entropy(logits, y)
            if not math.isfinite(loss):
                raise RuntimeError(f"non-finite training loss at step {step}")
            model.backward(dlogits)
            clip_grad_norm(model.parameters(), args.grad_clip)
            optimizer.step(lr=lr, weight_decay=args.weight_decay)

            interval_loss += loss
            interval_count += 1

            if step == 1:
                now = time.perf_counter()
                log.line(
                    f"step {step:4d} | train {loss:.4f} | lr {lr:.6f} | {now - start_time:6.1f}s"
                )

            should_eval = step % args.eval_every == 0 or step == args.steps
            if should_eval:
                now = time.perf_counter()
                train_loss = interval_loss / interval_count
                val_loss = evaluate(model, val_batches)
                last_val = val_loss
                last_train = train_loss
                if val_loss < best_val:
                    best_val = val_loss
                    best_step = step
                log.line(
                    f"step {step:4d} | train {train_loss:.4f} | val {val_loss:.4f} | "
                    f"lr {lr:.6f} | {now - start_time:6.1f}s | {now - last_report_time:5.1f}s since last"
                )
                # Always keep the latest weights on disk. The final evaluation
                # writes the checkpoint that matches the final loss below.
                save_checkpoint(
                    args.out,
                    model,
                    tokenizer,
                    step=step,
                    losses={
                        "train": round(train_loss, 4),
                        "val": round(val_loss, 4),
                        "final_val": round(last_val, 4),
                        "best_val": round(best_val, 4),
                        "best_step": best_step,
                    },
                )
                interval_loss = 0.0
                interval_count = 0
                last_report_time = now

        total_time = time.perf_counter() - start_time
        size_mb = Path(args.out).stat().st_size / (1024 * 1024)
        log.line("")
        log.line(f"final train loss: {last_train:.4f} (mean over the last reporting interval)")
        log.line(f"final val loss: {last_val:.4f}")
        log.line(f"best val loss: {best_val:.4f} at step {best_step}")
        log.line(f"checkpoint: {args.out} ({size_mb:.2f} MB, saved at step {args.steps})")
        log.line(f"total time: {total_time:.1f}s")
    finally:
        log.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
