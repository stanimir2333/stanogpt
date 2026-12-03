"""Build the tokenizer + token binaries that train.py reads.

    python prep.py

Byte-level BPE (~3 chars per token) replaces the old character-level tokenizer
(1 char per token), so the same corpus becomes ~3x fewer training tokens. Tokens
are written as uint16 (2 bytes each) instead of int64 (8 bytes each).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

try:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
except ImportError:  # pragma: no cover
    raise SystemExit(
        "Missing dependency. Run:  pip install tokenizers numpy"
    )

BASE_DIR = Path(__file__).resolve().parent
SPECIAL_TOKENS = ["<|endoftext|>"]


def train_tokenizer(sample: str, vocab_size: int, verbose: bool = True) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator([sample], trainer=trainer)

    if verbose:
        print(f"Tokenizer trained: vocab {tok.get_vocab_size()}")
    return tok


def encode_corpus(tok: Tokenizer, text: str, chunk: int = 1 << 20, group: int = 8):
    parts = []
    total_chars = 0
    total_tokens = 0
    n = len(text)
    i = 0
    start = time.time()

    while i < n:
        batch = []
        for _ in range(group):
            if i >= n:
                break
            batch.append(text[i : i + chunk])
            total_chars += len(batch[-1])
            i += chunk

        for enc in tok.encode_batch(batch, add_special_tokens=False):
            ids = np.asarray(enc.ids, dtype=np.uint16)
            parts.append(ids)
            total_tokens += ids.size

        elapsed = time.time() - start
        rate = total_tokens / elapsed if elapsed > 0 else 0.0
        print(
            f"  {total_chars/1e6:6.1f}/{n/1e6:.1f} MB chars -> "
            f"{total_tokens/1e6:6.2f}M tokens "
            f"({total_chars/max(total_tokens,1):.2f} chars/token, {rate/1e6:.2f}M tok/s)",
            flush=True,
        )

    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16)


def main() -> None:
    ap = argparse.ArgumentParser(description="Tokenize corpus for StanoGPT")
    ap.add_argument("--data", default=str(BASE_DIR / "input.txt"), help="source text file")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--sample-mb", type=float, default=12.0,
                    help="corpus megabytes used to train the BPE merges")
    ap.add_argument("--out-dir", default=str(BASE_DIR))
    ap.add_argument("--tokenizer", default=None, help="reuse an existing tokenizer.json")
    args = ap.parse_args()

    if not 256 <= args.vocab_size <= 65536:
        raise SystemExit("--vocab-size must be between 256 and 65536 (uint16 tokens)")

    data_path = Path(args.data)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = Path(args.tokenizer) if args.tokenizer else out_dir / "tokenizer.json"

    if not data_path.exists():
        raise SystemExit(f"Corpus not found: {data_path}")

    start = time.time()
    text = data_path.read_text(encoding="utf-8")
    chars = len(text)
    if chars < 200:
        raise SystemExit("Dataset too small to train on")

    print(f"Corpus: {data_path.name} — {chars:,} chars ({chars/1e6:.1f} MB)")

    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
        print(f"Reusing tokenizer: {tok_path.name} (vocab {tok.get_vocab_size()})")
    else:
        sample_mb = max(1.0, args.sample_mb)
        sample_chars = min(chars, int(sample_mb * 1_000_000))
        print(f"Training BPE: vocab {args.vocab_size} on {sample_chars/1e6:.0f} MB sample")
        tok = train_tokenizer(text[:sample_chars], args.vocab_size)
        tok.save(str(tok_path))
        print(f"Saved tokenizer: {tok_path}")

    vocab_size = tok.get_vocab_size()

    print("Encoding corpus...")
    tokens = encode_corpus(tok, text)
    total = tokens.size
    if total < 2:
        raise SystemExit("Tokenizer produced no tokens")

    split = int((1.0 - args.val_frac) * total)
    train_tokens, val_tokens = tokens[:split], tokens[split:]

    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    train_tokens.tofile(str(train_bin))
    val_tokens.tofile(str(val_bin))

    ratio = chars / total
    print("")
    print(f"Tokens total : {total:,}  ({ratio:.2f} chars/token)")
    print(f"Old char-level would be: {chars:,} tokens "
          f"-> {chars/total:.2f}x fewer tokens now")
    print(f"train.bin    : {train_tokens.size:,} tokens, {train_bin.stat().st_size/1e6:.1f} MB uint16")
    print(f"val.bin      : {val_tokens.size:,} tokens, {val_bin.stat().st_size/1e6:.1f} MB uint16")
    print(f"Old int64 layout would be: {total*8/1e6:.1f} MB")
    print(f"Elapsed      : {time.time() - start:.1f}s")
    print("")
    print("Next:  python train.py")
    if vocab_size != args.vocab_size:
        print(f"(note: tokenizer vocab is {vocab_size}, not {args.vocab_size})")


if __name__ == "__main__":
    main()
