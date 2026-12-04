# 🤖 StanoGPT

**A tiny language model built from scratch using Python and PyTorch.**

StanoGPT is an experimental, byte-level Transformer language model. Its goal is to learn text patterns and generate text based on its training data.

## ✨ Features

- Custom Transformer architecture with tied input/output embeddings.
- Byte-level BPE tokenizer (~3 characters per token instead of 1).
- KV-cached generation: one token per forward pass.
- GPU acceleration with CUDA, bf16 autocast and TF32.
- Train on your own text dataset.
- Resumable training with validation tracking.
- Small model (~5.9M parameters), runs on a 4 GB laptop GPU.

## 📂 Project Structure

```text
StanoGPT/
├── model.py         # Shared architecture + checkpoint helpers
├── prep.py          # Builds tokenizer.json, train.bin, val.bin
├── train.py         # Training script
├── chat.py          # Chat interface
├── datasetpull.py   # Optional: parquet -> plain text corpus
├── input.txt        # Training dataset (plain text)
├── stanogpt.pth     # Trained model checkpoint
├── .gitignore
└── README.md
```

## 💻 Requirements

- Python 3.10 or newer
- PyTorch
- `numpy`, `tokenizers`, `pandas`, `pyarrow` (last two only for `datasetpull.py`)

A GPU is recommended, but CPU training works too (much slower).

## 📥 Installation

```bash
git clone https://github.com/stanimir2333/stanogpt
cd stanogpt
```

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch numpy tokenizers
```

**Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy tokenizers
```

For NVIDIA GPU builds see https://pytorch.org/get-started/locally/

## 🚀 Running StanoGPT

```bash
python chat.py            # loads stanogpt.pth
python chat.py other.pth  # or any other checkpoint
```

## 📚 Building a free corpus

```bash
python corpus.py                 # Simple Wikipedia dump (CC BY-SA 4.0) + TinyStories (CDLA)
python corpus.py --books 30      # add Project Gutenberg public-domain books when it is up
python corpus.py --repair        # re-clean + dedupe the existing input.txt
python essays.py                 # append ~20 MB of public-domain essays (no stories)
```

English only, no paywalled or ToS-hostile scraping. Original corpus is backed up
to `input.original.txt`; licences recorded in `data_sources.md`.

## 🧠 Training Your Own Model

Two steps. Tokenize first, then train:

```bash
python prep.py     # tokenizer.json + train.bin + val.bin
python train.py    # stanogpt.pth
```

`prep.py` reports chars/token and how many times smaller the token count is
versus the old character-level pipeline. Re-run it whenever `input.txt` changes.

`train.py` flags:

| Flag | Default | Meaning |
|---|---|---|
| `--batch-size` | 48 | sequences per step |
| `--grad-accum` | 1 | gradient accumulation steps |
| `--max-iters` | 15000 | total optimiser steps |
| `--lr` | 3e-4 | peak learning rate (warmup + cosine decay) |
| `--eval-interval` | 250 | steps between validation runs |
| `--time-budget` | 0 | stop after N seconds (0 = unlimited) |
| `--resume` | off | continue from `--ckpt`, restoring optimiser state |
| `--ckpt` | stanogpt.pth | output/resume checkpoint |
| `--n-embd / --n-head / --n-layer / --block-size / --dropout` | see below | architecture overrides |

```bash
python train.py --resume
python train.py --max-iters 3000 --time-budget 900 --ckpt run2.pth
```

## ⚙️ Model Configuration

Defaults live in `model.py` (`GPTConfig`) and are saved into every checkpoint, so
`chat.py` always rebuilds the exact architecture the weights were trained with.

| Parameter | Value |
|---|---|
| `n_embd` | 256 |
| `n_head` | 8 (head size 32) |
| `n_layer` | 6 |
| `block_size` | 512 |
| `dropout` | 0.05 |
| `vocab_size` | 4096 (BPE) |

`n_embd` must be divisible by `n_head`. Change either in `model.py`, retrain, and
`chat.py` follows automatically.

## 🗂️ Optional: building a corpus from parquet

```bash
python datasetpull.py train-00000-of-00001.parquet
python prep.py --data natural-questions.txt
```

Deduplicates questions and caps answer length. Refuses to overwrite `input.txt`
unless you pass `--force`.

## 📱 Android Support

Running StanoGPT on Android through Termux is VERY experimental. CPU inference
works but is slow; `tokenizers` needs a wheel for your ABI.

## ⚠️ Limitations

- ~5.9M parameters, byte-level BPE tokenizer.
- Knowledge is limited to the training corpus.
- Output may be incorrect or meaningless.
- Not comparable to modern large language models.

## 🛠️ Technologies

- Python
- PyTorch
- Transformer architecture
- HuggingFace `tokenizers` (BPE)
- CUDA (optional)

## 📜 License

peter

## ❤️ About

StanoGPT is a personal AI experiment created to explore how language models work.

## 🌐 Web UI

`index.html` is a static chat page. It never runs `chat.py` itself: on GitHub
Pages, `python -m http.server` or `npm start` the model runs in the browser
(`web/gpt.js` forward pass + `web/bpe.js` tokenizer over the exported weights).

```bash
python export_web.py     # regenerates web/model.bin, web/model.json, web/tokenizer.json
python -m http.server 8000      # static, in-browser inference
npm install && npm start        # same thing on http://localhost:3000
python server.py                # http://127.0.0.1:8000 with the real model (GPU if present)
```

`server.py` serves the same page plus `POST /api/generate`, so replies come from
`chat.py`'s checkpoint and the page switches to the Python backend automatically.

### GitHub Pages

Push the repo and set Settings → Pages → Source: *Deploy from a branch*,
branch `main`, folder `/ (root)`. `web/model.bin` is plain (23.7 MB, not LFS)
so Pages can serve it. `python export_web.py` must be re-run after retraining.
