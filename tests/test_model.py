import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prim.model import ModelConfig, PrimLM  # noqa: E402
from prim.nn import causal_mask, cross_entropy  # noqa: E402
from prim.optim import AdamW  # noqa: E402


def tiny_config(vocab_size=32, context_size=12):
    return ModelConfig(
        vocab_size=vocab_size,
        context_size=context_size,
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
    )


class ModelTests(unittest.TestCase):
    def test_causal_mask_is_lower_triangular(self):
        mask = causal_mask(4)
        expected = np.array(
            [
                [True, False, False, False],
                [True, True, False, False],
                [True, True, True, False],
                [True, True, True, True],
            ]
        )
        np.testing.assert_array_equal(mask, expected)

    def test_no_peeking_at_future_tokens(self):
        config = tiny_config(vocab_size=40, context_size=8)
        model = PrimLM(config, seed=123)

        prefix = [1, 7, 3, 9]
        x_original = np.array([prefix + [5, 6, 7, 8]], dtype=np.int64)
        x_changed = np.array([prefix + [25, 26, 27, 28]], dtype=np.int64)

        logits_original = model.forward(x_original)
        logits_changed = model.forward(x_changed)

        # Logits for positions 0..3 must not change when tokens 4..7 change.
        np.testing.assert_allclose(
            logits_original[:, : len(prefix), :],
            logits_changed[:, : len(prefix), :],
            rtol=1e-5,
            atol=1e-5,
        )
        # Guard against a vacuous test: future positions really do change.
        self.assertGreater(
            float(np.max(np.abs(logits_original[:, len(prefix) :, :] - logits_changed[:, len(prefix) :, :]))),
            1e-4,
        )

    def test_tiny_batch_overfits(self):
        config = tiny_config(vocab_size=32, context_size=12)
        model = PrimLM(config, seed=7)
        optimizer = AdamW(model.parameters(), lr=0.03, betas=(0.9, 0.999), weight_decay=0.0)

        rng = np.random.default_rng(3)
        x = rng.integers(0, config.vocab_size, size=(3, config.context_size))
        y = rng.integers(0, config.vocab_size, size=(3, config.context_size))

        losses = []
        for _ in range(45):
            model.zero_grad()
            loss, dlogits = cross_entropy(model.forward(x), y)
            model.backward(dlogits)
            optimizer.step()
            losses.append(loss)

        # A single small batch should drop sharply when the model can memorize it.
        self.assertLess(losses[-1], losses[0] * 0.35)
        self.assertLess(losses[-1], 0.75)
        self.assertTrue(np.isfinite(losses).all())

    def test_backward_matches_finite_difference(self):
        config = ModelConfig(
            vocab_size=9,
            context_size=4,
            d_model=8,
            n_layers=1,
            n_heads=2,
            d_ff=16,
        )
        model = PrimLM(config, seed=11)
        rng = np.random.default_rng(5)
        x = rng.integers(0, config.vocab_size, size=(2, config.context_size))
        y = rng.integers(0, config.vocab_size, size=(2, config.context_size))

        model.zero_grad()
        _, dlogits = cross_entropy(model.forward(x), y)
        model.backward(dlogits)

        eps = 1e-3
        checked = 0
        for name, param in model.named_parameters():
            flat_data = param.data.reshape(-1)
            flat_grad = param.grad.reshape(-1)
            # Check the first and last entry of every parameter tensor.
            indices = sorted({0, flat_data.size - 1})
            for index in indices:
                original = flat_data[index]
                flat_data[index] = original + eps
                plus, _ = cross_entropy(model.forward(x), y)
                flat_data[index] = original - eps
                minus, _ = cross_entropy(model.forward(x), y)
                flat_data[index] = original

                numeric = (plus - minus) / (2.0 * eps)
                analytic = float(flat_grad[index])
                with self.subTest(parameter=name, index=index):
                    self.assertTrue(
                        abs(numeric - analytic) <= 2e-2 * max(1.0, abs(analytic)),
                        f"{name}[{index}]: numeric={numeric:.6g}, analytic={analytic:.6g}",
                    )
                checked += 1
        self.assertGreater(checked, 10)

    def test_dropout_is_random_in_train_mode_and_off_in_eval_mode(self):
        config = ModelConfig(
            vocab_size=20,
            context_size=4,
            d_model=16,
            n_layers=1,
            n_heads=2,
            d_ff=32,
            dropout=0.25,
        )
        model = PrimLM(config, seed=4)
        x = np.array([[1, 2, 3, 4]], dtype=np.int64)

        model.train()
        train_a = model.forward(x)
        train_b = model.forward(x)
        self.assertFalse(np.allclose(train_a, train_b))

        model.eval()
        eval_a = model.forward(x)
        eval_b = model.forward(x)
        np.testing.assert_array_equal(eval_a, eval_b)

        model.train()
        self.assertFalse(np.allclose(eval_a, model.forward(x)))

    def test_context_limit_and_bad_tokens_are_rejected(self):
        config = tiny_config(vocab_size=20, context_size=4)
        model = PrimLM(config, seed=1)
        with self.assertRaises(ValueError):
            model.forward(np.zeros((1, 5), dtype=np.int64))
        with self.assertRaises(ValueError):
            model.forward(np.array([[20]], dtype=np.int64))


if __name__ == "__main__":
    unittest.main()
