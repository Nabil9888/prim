import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prim.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from prim.model import ModelConfig, PrimLM  # noqa: E402
from prim.tokenizer import BPETokenizer  # noqa: E402

TEXT = (
    "Q: What is Prim?\nA: Prim is a tiny language model built from scratch.\n\n"
    "Q: What is the sun?\nA: The sun is a star. It gives light and heat to Earth.\n\n"
    "A small model learns to predict the next token from a small corpus.\n\n"
) * 3


class CheckpointTests(unittest.TestCase):
    def _build(self):
        tokenizer = BPETokenizer.train(TEXT, vocab_size=272)
        config = ModelConfig(
            vocab_size=tokenizer.vocab_size,
            context_size=16,
            d_model=16,
            n_layers=2,
            n_heads=2,
            d_ff=32,
        )
        model = PrimLM(config, seed=42)
        return model, tokenizer

    def test_save_and_load_round_trip(self):
        model, tokenizer = self._build()
        x = np.array([[5, 10, 200, 271, 7, 8]], dtype=np.int64)
        z = np.array([[2, 3, 4]], dtype=np.int64)
        expected_logits = model.forward(x)
        expected_next = model.forward(z)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "nested" / "prim_test.npz"
            saved = save_checkpoint(path, model, tokenizer, step=17, losses={"val": 1.25})
            self.assertEqual(saved, path)
            self.assertTrue(path.is_file())

            restored = load_checkpoint(path)
            loaded_model = restored["model"]
            loaded_tokenizer = restored["tokenizer"]

            self.assertEqual(restored["step"], 17)
            self.assertEqual(restored["losses"], {"val": 1.25})
            self.assertEqual(restored["config"].to_dict(), model.config.to_dict())
            self.assertEqual(loaded_tokenizer.vocab_size, tokenizer.vocab_size)
            self.assertEqual(loaded_tokenizer.merges, tokenizer.merges)
            self.assertEqual(
                loaded_tokenizer.encode("Q: What is Prim?\nA:"),
                tokenizer.encode("Q: What is Prim?\nA:"),
            )

            for name, param in model.named_parameters():
                np.testing.assert_array_equal(loaded_model.state_dict()[name], param.data)

            np.testing.assert_allclose(loaded_model.forward(x), expected_logits, rtol=0, atol=1e-6)
            np.testing.assert_allclose(loaded_model.forward(z), expected_next, rtol=0, atol=1e-6)

    def test_bad_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "not_a_checkpoint.npz"
            np.savez(path, hello=np.array([1, 2, 3]))
            with self.assertRaises(ValueError):
                load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
