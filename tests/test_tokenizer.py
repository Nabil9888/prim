import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prim.tokenizer import BPETokenizer  # noqa: E402

TRAIN_TEXT = (
    "Q: What is the sun?\nA: The sun is a star. It gives light and heat to Earth.\n\n"
    "Q: What is the moon?\nA: The moon is a rocky world that moves around Earth.\n\n"
    "The sky is blue on a clear day. The sun is bright. The moon is bright at night.\n\n"
    "A small model reads a small text and learns to predict the next token.\n"
) * 3


class TokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = BPETokenizer.train(TRAIN_TEXT, vocab_size=272)

    def test_training_produces_exact_vocabulary(self):
        self.assertEqual(self.tokenizer.vocab_size, 272)
        self.assertEqual(len(self.tokenizer.merges), 16)

    def test_round_trip(self):
        samples = [
            "",
            "Q: What is the sun?\nA: The sun is a star.",
            "The sky is blue on a clear day.\n\n",
            "  two  spaces\tand a tab\n",
            "café — naïve UTF-8 ✓ 123",
            TRAIN_TEXT[:500],
        ]
        for text in samples:
            with self.subTest(text=text[:40]):
                ids = self.tokenizer.encode(text)
                self.assertTrue(all(0 <= token_id < self.tokenizer.vocab_size for token_id in ids))
                self.assertEqual(self.tokenizer.decode(ids), text)

    def test_merges_reduce_token_count(self):
        text = "The sun is a star. The moon is bright."
        ids = self.tokenizer.encode(text)
        self.assertLess(len(ids), len(text.encode("utf-8")))

    def test_dict_round_trip(self):
        restored = BPETokenizer.from_dict(self.tokenizer.to_dict())
        self.assertEqual(restored.merges, self.tokenizer.merges)
        self.assertEqual(restored.vocab_size, self.tokenizer.vocab_size)
        sample = "Q: What is the moon?\nA: The moon is bright at night."
        self.assertEqual(restored.encode(sample), self.tokenizer.encode(sample))
        self.assertEqual(restored.decode(self.tokenizer.encode(sample)), sample)

    def test_invalid_vocab_and_token_id(self):
        with self.assertRaises(ValueError):
            BPETokenizer.train(TRAIN_TEXT, vocab_size=255)
        with self.assertRaises(ValueError):
            self.tokenizer.decode([9999])


if __name__ == "__main__":
    unittest.main()
