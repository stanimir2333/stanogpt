"""Talk to a trained StanoGPT checkpoint.

    python chat.py                 # uses stanogpt.pth
    python chat.py other.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from model import build_model, is_legacy_checkpoint, load_checkpoint

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent


def load(path: Path):
    ckpt = load_checkpoint(path)
    if is_legacy_checkpoint(ckpt):
        print("This checkpoint is the old character-level model (no BPE tokenizer).")
        print("It cannot be used by the new chat script. Build a new one with:")
        print("    python prep.py")
        print("    python train.py")
        raise SystemExit(1)

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(ckpt["tokenizer"])
    return ckpt, tokenizer, build_model(ckpt)


def main() -> None:
    ap = argparse.ArgumentParser(description="Chat with StanoGPT")
    ap.add_argument("checkpoint", nargs="?", default=str(BASE_DIR / "stanogpt.pth"))
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--repeat-penalty", type=float, default=1.05)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"Loading {Path(args.checkpoint).name} on {device}...")
    ckpt, tokenizer, model = load(Path(args.checkpoint))
    model = model.to(device).eval()

    cfg = model.cfg
    print("\nModel configuration:")
    print(f"Parameters: {model.num_params():,}")
    print(f"Embedding: {cfg.n_embd} | Heads: {cfg.n_head} (head {cfg.head_size})")
    print(f"Layers: {cfg.n_layer} | Context: {cfg.block_size} | Vocab: {cfg.vocab_size}")
    if ckpt.get("step"):
        print(f"Training step: {ckpt['step']}")
    if ckpt.get("val_loss") is not None:
        print(f"Validation loss: {ckpt['val_loss']:.4f}")

    temperature = args.temperature
    max_tokens = args.tokens
    top_k = args.top_k
    repeat_penalty = args.repeat_penalty

    print("\n========================")
    print("       STANOGPT V2")
    print("========================")
    print("Type 'exit' to quit.")
    print("Type '/temp 0.8' to change temperature.")
    print("Type '/tokens 500' to change response length.")
    print("Type '/topk 40' to change sampling cut-off (0 = off).")
    print("Type '/rep 1.05' to change repetition penalty (1.0 = off).")
    print("Type '/info' to show model information.\n")

    while True:
        try:
            prompt = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if prompt.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not prompt.strip():
            continue

        try:
            if prompt.startswith("/temp "):
                temperature = max(0.01, min(float(prompt.split()[1]), 5.0))
                print(f"Temperature: {temperature}")
                continue
            if prompt.startswith("/tokens "):
                max_tokens = max(1, min(int(prompt.split()[1]), 2000))
                print(f"Max tokens: {max_tokens}")
                continue
            if prompt.startswith("/topk "):
                top_k = max(0, min(int(prompt.split()[1]), 1000))
                print(f"Top-k: {top_k or 'off'}")
                continue
            if prompt.startswith("/rep "):
                repeat_penalty = max(1.0, min(float(prompt.split()[1]), 3.0))
                print(f"Repetition penalty: {repeat_penalty}")
                continue
            if prompt == "/info":
                print(f"Device: {device}")
                print(f"Vocabulary: {cfg.vocab_size}")
                print(f"Parameters: {model.num_params():,}")
                print(f"Context size: {cfg.block_size}")
                print(f"Temperature: {temperature}")
                print(f"Max tokens: {max_tokens}")
                print(f"Top-k: {top_k or 'off'}")
                print(f"Repetition penalty: {repeat_penalty}")
                continue
        except (ValueError, IndexError):
            print("Invalid command or value.")
            continue

        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids:
            print("[No known tokens in prompt]")
            continue

        context = torch.tensor([ids], dtype=torch.long, device=device)
        print("StanoGPT: ", end="", flush=True)

        emitted: list[int] = []
        shown = ""

        def on_token(token: int) -> None:
            nonlocal shown
            emitted.append(token)
            text = tokenizer.decode(emitted)
            print(text[len(shown):], end="", flush=True)
            shown = text

        with torch.inference_mode():
            model.generate(
                context,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k if top_k > 0 else None,
                repetition_penalty=repeat_penalty,
                on_token=on_token,
            )

        print("\n")


if __name__ == "__main__":
    main()
