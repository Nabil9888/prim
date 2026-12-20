# Prim

Prim is a tiny decoder-only transformer language model written from scratch. It learns next-token prediction from one small English corpus in this repository. You can ask it a few simple questions in a `Q:` / `A:` format, or give it the start of a story and let it continue.

Prim is a learning project, not a general assistant. It is built for Nabil Arefin.

> **Tiny model, honest limit:** Prim has 198,784 parameters and learned from 28,638 characters of text. It is **not** a chat bot like ChatGPT. It has no general knowledge, no reasoning, no web access, and no safety tuning. It repeats patterns from its corpus. When a prompt is close to that corpus, the output can be clean and useful. Other prompts, or other random seeds, can produce broken words or wrong answers.

## What is in this repository

| Path | What it does |
| --- | --- |
| `prim/tokenizer.py` | Byte-level BPE tokenizer, trained from scratch on the corpus |
| `prim/nn.py` | Layers with hand-written forward and backward passes: Linear, LayerNorm, GELU, causal self-attention, MLP, dropout, cross entropy |
| `prim/model.py` | `PrimLM`: embeddings, transformer blocks, tied output head, checkpoint state |
| `prim/optim.py` | AdamW and global gradient clipping |
| `prim/data.py` | Random next-token batches and fixed validation batches |
| `prim/generate.py` | Temperature and top-k sampling, stop text |
| `prim/checkpoint.py` | Save and load weights, config, and tokenizer in one `.npz` file |
| `train.py` | Trains the tokenizer and model from zero; writes the checkpoint and training log |
| `generate.py` | Command-line generation and an interactive Q&A loop |
| `demo.py` | Local web demo, using only the Python standard library |
| `corpus/prim_corpus.txt` | The bundled English corpus: 111 Q&A pairs, simple stories, and notes |
| `docs/training_log.txt` | The short training log with losses |
| `tests/` | Tokenizer, model, mask, overfit, gradient, and checkpoint tests |

The trained checkpoint is not committed. `checkpoints/` is ignored by Git because a checkpoint is a generated build output. Run `python train.py` once to create `checkpoints/prim_small.npz` (about 0.72 MB).

## Implementation choice

**Path chosen: Python and NumPy only.** NumPy is used only for basic array math: matrix multiplication, `exp`, `tanh`, sums, and similar operations. It is not used as a machine-learning framework.

- The tokenizer is written here. No `tokenizers` or `tiktoken` library is used.
- The transformer, loss, backward passes, AdamW optimizer, and sampler are written here. No PyTorch, TensorFlow, or JAX is used. No autograd engine is used: every layer in `prim/nn.py` has its own analytic backward pass.
- There are no pretrained weights, no OpenAI or other API calls, and no ready-made LLM code. The code was written for this repository.
- A finite-difference test checks the hand-written gradients.

## How Prim works

### 1. Tokenizer

`prim/tokenizer.py` implements byte-level byte-pair encoding (BPE):

1. Text is split into small chunks: words, numbers, punctuation, and whitespace. A leading space stays with the next word.
2. Each chunk starts as UTF-8 bytes, with token ids `0..255`.
3. Training finds the most frequent adjacent pair of symbols and merges it into a new token. It repeats this 128 times.
4. The vocabulary has 384 tokens: 256 bytes plus 128 learned merges.

There are no unknown tokens. Any UTF-8 string can fall back to its bytes. Text such as `café` and `—` round-trips correctly, even though the bundled corpus is plain ASCII English. The merge table is saved inside the checkpoint, so no separate tokenizer file is required.

On the bundled corpus, the tokenizer turns 28,638 characters into 15,149 tokens, about 1.89 characters per token.

### 2. Model

`PrimLM` is a small decoder-only transformer. It reads a sequence of token ids and returns a score (logit) for every possible next token at every position.

| Part | Details |
| --- | --- |
| Token embedding | Learned table, 384 x 64 |
| Positional embedding | Learned table, 128 x 64 (one row per context position) |
| Blocks | 4 identical decoder blocks, pre-normalization style |
| Self-attention | 4 heads, head size 16, causal mask |
| MLP | 64 -> 192 -> 64 with GELU |
| Normalization | LayerNorm before attention and MLP, and a final LayerNorm |
| Residual connections | Around attention and around the MLP in every block |
| Output head | Tied to the token embedding matrix: `logits = hidden @ embedding.T` |
| Total parameters | 198,784 |

**Causal mask.** In each attention layer, query position `i` can attend to key positions `0..i` only. Future positions get score `-inf`, so their softmax weight is exactly zero. A test changes tokens at positions 4..7 and verifies that logits at positions 0..3 do not change.

**Dropout.** `PrimLM` supports dropout in the embedding, attention weights, MLP hidden layer, and residual branches. Dropout is off during sampling and evaluation. The final training run used dropout 0.

### 3. Training

Each training step takes 16 random windows of 128 tokens from the training split. The input is the window; the target is the same window shifted by one token. The model predicts the next token at every position, and the mean cross entropy is the loss.

The loss gradient goes backward by hand through the output head, final LayerNorm, each block (MLP branch, then attention branch), and both embedding tables. Gradients are clipped to a global norm of 1.0. AdamW updates the weights.

| Setting | Value |
| --- | --- |
| Corpus | `corpus/prim_corpus.txt`, 28,638 characters, 15,149 tokens |
| Split | First 95% train (14,391 tokens), last 5% validation (758 tokens) |
| Vocabulary | 384 tokens, 128 BPE merges |
| Context size | 128 tokens |
| Batch size | 16 |
| Steps | 1,800 |
| Peak learning rate | 0.003, linear warmup for 100 steps, cosine decay to 10% |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.02 (matrices only) |
| Dropout | 0 |
| Seed | 1337 |
| Runtime | CPU; about 240 seconds on 2 cores |

The corpus has two kinds of material:

- Simple Q&A pairs in the exact form `Q: question` then `A: answer`, separated by blank lines.
- Short original stories and notes about the sun, water, plants, a robot, a library, and other simple topics. Some sentences repeat facts from the Q&A section.

### 4. Sampling

`prim/generate.py` encodes the prompt and generates one token at a time. Each new token is appended, and the window is cropped to the last 128 tokens.

- `temperature`: divides the logits. `0` means greedy choice of the highest-scoring token. Higher values make output more random.
- `top-k`: keeps the `k` highest-scoring tokens and gives all others probability zero. `0` disables top-k.
- `stop`: generation ends when this text appears; the default is a blank line (`\n\n`), and the stop text is removed. An empty string disables it.

The checkpoint stores the model weights, model config, tokenizer merges, training step, and loss values.

## Quick start

Requires Python 3.10 or newer and NumPy. Tested with Python 3.12.3 and NumPy 2.5.5 on CPU.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Train Prim once to create `checkpoints/prim_small.npz`. The training log and sample outputs below come from this default run:

```bash
python train.py
```

This trains the tokenizer and model, writes `checkpoints/prim_small.npz`, and rewrites `docs/training_log.txt`. It takes about 4 minutes on 2 CPU cores. Useful options:

```bash
python train.py --help
python train.py --steps 1800 --batch-size 16 --context-size 128 --d-model 64 \
  --layers 4 --heads 4 --d-ff 192 --lr 0.003 --warmup 100 --dropout 0 --seed 1337
```

`checkpoints/` is ignored by Git, so the generated checkpoint does not make the repository larger. The training log in `docs/` is committed as a record of the run.

## Run Prim

### Ask a question

```bash
python generate.py --ask "What is the sun?" --temperature 0.7 --top-k 40 --seed 7
```

`--ask` wraps the text as `Q: <question>` and `A:` so it matches the corpus format.

### Continue text

```bash
python generate.py --prompt "The sun looked down and smiled." --temperature 0.7 --top-k 40 --seed 7
```

### Interactive loop

```bash
python generate.py --interactive
```

Other options: `--checkpoint PATH`, `--max-new-tokens N` (default 120), `--top-k 0` (off), `--temperature 0` (greedy), `--stop ""` (no stop text), and `--seed N`.

### Web demo

```bash
python demo.py
# Open http://localhost:8000
```

Use `--port` and `--host` to change the address, for example `python demo.py --host 0.0.0.0 --port 3000`. The page has two modes: "Ask a question" wraps your text as Q&A, and "Continue text" uses your text as a raw prompt. It has temperature, top-k, and max-token controls. The server uses only Python's standard library. It has no login, so use it locally or on a trusted network.

## Sample outputs

These are real outputs from the checkpoint made by the default training run (`checkpoints/prim_small.npz`, step 1800). They are not edited. Each sample is reproducible with the shown command and seed.

Sampled Q&A (`temperature 0.7`, `top-k 40`, `seed 7`):

```text
$ python generate.py --ask "What is the sun?" --temperature 0.7 --top-k 40 --seed 7
Q: What is the sun?
A: The sun is a star. It gives light and heat to Earth.

$ python generate.py --ask "What is water made of?" --temperature 0.7 --top-k 40 --seed 7
Q: What is water made of?
A: Water is made of hydrogen and oxygen. It is needed by all living things.

$ python generate.py --ask "What is a library?" --temperature 0.7 --top-k 40 --seed 7
Q: What is a library?
A: A library is a place where people can read and borrow books.

$ python generate.py --ask "What is two plus two?" --temperature 0.7 --top-k 40 --seed 7
Q: What is two plus two?
A: Two plus two is four.
```

Greedy Q&A (`temperature 0`, `top-k 0`) is usually steadier:

```text
$ python generate.py --ask "What is Prim?" --temperature 0 --top-k 0
Q: What is Prim?
A: Prim is a tiny language model. It learns to predict the next token in a piece of text.

$ python generate.py --ask "What is the moon?" --temperature 0 --top-k 0
Q: What is the moon?
A: The moon is a rocky world that moves around Earth. It shines at night with light from the sun.
```

Text continuation:

```text
$ python generate.py --prompt "The sun looked down and smiled." --temperature 0.7 --top-k 40 --seed 7
The sun looked down and smiled. "Good morning, little cloud," said the sun. "Good morning, sun," said the cloud. "You are very warm today."

$ python generate.py --prompt "The little robot looked at the stars and said," --temperature 0.7 --top-k 40 --seed 11
The little robot looked at the stars and said, "I want to know what is out there."
```

### When it fails

The same question can work with one seed and fail with another. This is a real output from that checkpoint:

```text
$ python generate.py --ask "How many days are in a week?" --temperature 0.7 --top-k 40 --seed 7
Q: How many days are in a week?
A: There are seventhy is a we of out do that the starr the Earth.
```

With seed 42, the same settings gave `There are seven days in a wek.` Greedy decoding gave the same misspelled `wek`. Low temperature and greedy decoding reduce broken words, but they do not fix the model's small size.

## Training log and final loss

The full log is in [`docs/training_log.txt`](docs/training_log.txt). Here is the short version:

```text
corpus: corpus/prim_corpus.txt (28,638 characters, 15,149 tokens)
tokenizer: byte-level BPE trained from scratch, vocab 384 (128 merges)
split: 14,391 train tokens / 758 validation tokens
model: PrimLM vocab=384 context=128 d_model=64 layers=4 heads=4 d_ff=192 dropout=0 (198,784 parameters)

step    1 | train 5.9579 | lr 0.000030 |    0.2s
step  100 | train 4.6598 | val 3.8790 | lr 0.003000 |   12.9s
step  200 | train 3.1429 | val 3.4745 | lr 0.002977 |   26.6s
step  400 | train 2.4266 | val 3.6109 | lr 0.002798 |   54.9s
step  600 | train 1.5807 | val 4.1683 | lr 0.002464 |   82.2s
step  800 | train 0.8051 | val 5.2521 | lr 0.002019 |  109.2s
step 1000 | train 0.4401 | val 6.1593 | lr 0.001525 |  135.6s
step 1200 | train 0.2891 | val 6.5178 | lr 0.001048 |  161.1s
step 1400 | train 0.2115 | val 6.9486 | lr 0.000652 |  186.5s
step 1600 | train 0.1770 | val 7.1146 | lr 0.000391 |  211.2s
step 1800 | train 0.1547 | val 7.2415 | lr 0.000300 |  239.5s

final train loss: 0.1547 (mean over the last reporting interval)
final val loss: 7.2415
best val loss: 3.4745 at step 200
checkpoint: checkpoints/prim_small.npz (0.72 MB, saved at step 1800)
total time: 240.4s
```

**What these numbers mean.** Training loss went down, but validation loss went up after step 200. That is overfitting: the model memorizes the small training split instead of learning to write new text. I kept the final step as the checkpoint used for the samples above because it gives readable Q&A and continuation text. A lower validation loss does not automatically make a better demo: in earlier runs, the best-validation checkpoint wrote broken text because it had not learned the Q&A patterns yet. The honest summary is that Prim is a tiny corpus memorizer. It is not a model that generalizes well.

## Tests

```bash
python -m unittest discover -s tests -v
```

Last run: **13 tests, all passed** (0.13 seconds).

| Test | What it checks |
| --- | --- |
| Tokenizer round-trip | `decode(encode(text)) == text`, including empty text, Q&A text, and non-ASCII UTF-8 |
| Tokenizer training and serialization | Exact vocabulary size, merges reduce token count, dictionary round-trip, invalid input rejected |
| Causal mask | The mask is lower-triangular; changing future tokens does not change earlier-position logits, while later positions do change |
| Tiny overfit step | 45 AdamW steps on one small batch sharply reduce loss, showing that forward and backward passes work together |
| Gradient check | Hand-written gradients for every parameter tensor match finite differences at sampled entries |
| Dropout mode | Dropout is random in training mode and the identity in evaluation mode |
| Checkpoint save/load | Config, tokenizer, step, losses, every weight, and logits are preserved; a bad file is rejected |
| Input validation | Sequences longer than the context size and token ids outside the vocabulary are rejected |

## Limits

- **Tiny by design.** 198,784 parameters, 4 layers, 64-dimensional hidden states, 128-token context. The context holds roughly 240 characters of Q&A or story text.
- **Not ChatGPT and not a chat bot.** It does not follow open-ended instructions, reason, calculate new problems, browse, remember earlier sessions, or use tools. It has no safety filter.
- **Memorization, not general knowledge.** Final train loss is 0.1547, final validation loss is 7.2415. The model works when the prompt looks like its corpus. It can also glue unrelated sentences together, misspell words, or loop.
- **Q&A needs the corpus format.** `generate.py --ask` and the web demo's "Ask a question" mode add `Q:` and `A:`. A bare question in raw mode is less likely to work.
- **Seed and sampling matter.** Output changes with the seed, temperature, and top-k. Greedy decoding (`--temperature 0`) is more repeatable. The sample outputs are real, but they are not a promise for every prompt.
- **English, ASCII corpus.** The tokenizer can encode any UTF-8 text, but the model was trained on 28,638 characters of simple English. It has no useful ability in other languages or code.
- **CPU only.** Training and sampling use NumPy on the CPU. There is no GPU code.

## License

MIT License. See [`LICENSE`](LICENSE). Copyright (c) 2026 Nabil Arefin.
