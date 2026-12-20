#!/usr/bin/env python3
"""Generate text with a trained Prim checkpoint.

Examples:
    python generate.py --ask "What is the sun?" --temperature 0.8 --top-k 40
    python generate.py --prompt "The little robot looked at the stars and said," --temperature 0.8 --top-k 40
    python generate.py --interactive
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from prim.checkpoint import load_checkpoint
from prim.generate import generate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text with Prim.")
    parser.add_argument("--checkpoint", default="checkpoints/prim_small.npz")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", help="raw prompt text to continue")
    mode.add_argument("--ask", help="a question; formatted as 'Q: ...\\nA:'")
    mode.add_argument("--interactive", action="store_true", help="read questions line by line")
    parser.add_argument("--temperature", type=float, default=0.8, help="0 = greedy; higher = more random")
    parser.add_argument("--top-k", type=int, default=40, help="sample from the k best tokens; 0 disables")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--stop",
        default="\n\n",
        help="stop when this text appears in the completion (default: blank line; empty string disables)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        checkpoint = load_checkpoint(args.checkpoint)
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"error: could not load checkpoint {args.checkpoint!r}: {exc}\n"
            "Train one first with: python train.py"
        )

    model = checkpoint["model"]
    tokenizer = checkpoint["tokenizer"]

    def run(prompt: str, rng: np.random.Generator) -> str:
        return generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            stop=args.stop,
            rng=rng,
        )

    try:
        if args.interactive:
            rng = np.random.default_rng(args.seed)
            print("Prim interactive Q&A. Type a question, or 'quit' to exit.", flush=True)
            while True:
                try:
                    question = input("You: ").strip()
                except EOFError:
                    print()
                    break
                if question.lower() in {"quit", "exit"}:
                    break
                if not question:
                    continue
                prompt = f"Q: {question}\nA:"
                print("Prim:" + run(prompt, rng) + "\n", flush=True)
            return 0

        rng = np.random.default_rng(args.seed)
        prompt = args.prompt if args.prompt is not None else f"Q: {args.ask}\nA:"
        completion = run(prompt, rng)
        print(prompt + completion, flush=True)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
