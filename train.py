"""Train StanoGPT on the token binaries produced by prep.py.

    python prep.py      # once, builds train.bin / val.bin + tokenizer.json
    python train.py     # writes stanogpt.pth

Resume / tuning:
    python train.py --resume
    python train.py --max-iters 3000 --time-budget 600
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from model import GPTConfig, StanoGPT, load_checkpoint, param_groups, save_checkpoint

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train StanoGPT")
    p.add_argument("--data-dir", default=str(BASE_DIR))
    p.add_argument("--ckpt", default=str(BASE_DIR / "stanogpt.pth"))
    p.add_argument("--tokenizer", default=None, help="defaults to <data-dir>/tokenizer.json")
    p.add_argument("--resume", action="store_true", help="continue from --ckpt")

    # Architecture (defaults come from the checkpoint when resuming)
    p.add_argument("--n-embd", type=int, default=None)
    p.add_argument("--n-head", type=int, default=None)
    p.add_argument("--n-layer", type=int, default=None)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)

    # Optimisation
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-iters", type=int, default=15000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--time-budget", type=float, default=0.0,
                   help="stop after this many seconds (0 = no limit)")
    p.add_argument("--no-sample", action="store_true", help="skip the sample text at the end")
    return p.parse_args()


def lr_at(step: int, total: int, base_lr: float, warmup: int, min_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    progress = min(max(progress, 0.0), 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * coeff)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp_dtype = torch.float32

    use_amp = device.type == "cuda"
    use_scaler = use_amp and amp_dtype == torch.float16
    print(f"Training on {device} | AMP {amp_dtype} | scaler {use_scaler}")

    # ------------------------------------------------------------------ data
    data_dir = Path(args.data_dir)
    train_path, val_path = data_dir / "train.bin", data_dir / "val.bin"
    for path in (train_path, val_path):
        if not path.exists():
            raise SystemExit(f"{path.name} missing. Run:  python prep.py")

    train_data = np.memmap(train_path, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_path, dtype=np.uint16, mode="r")

    tokenizer_path = Path(args.tokenizer) if args.tokenizer else data_dir / "tokenizer.json"
    if not tokenizer_path.exists():
        raise SystemExit(f"{tokenizer_path} missing. Run:  python prep.py")
    tokenizer_json = tokenizer_path.read_text(encoding="utf-8")

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(tokenizer_json)
    vocab_size = tokenizer.get_vocab_size()

    # ----------------------------------------------------------------- model
    ckpt_path = Path(args.ckpt)
    resume_ckpt = None

    if args.resume:
        resume_ckpt = load_checkpoint(ckpt_path)
        if "tokenizer" not in resume_ckpt:
            raise SystemExit(
                "Checkpoint is the old character-level model; cannot resume with BPE.\n"
                "Train a fresh model instead (drop --resume)."
            )

    arch_overridden = any(
        v is not None
        for v in (args.n_embd, args.n_head, args.n_layer, args.block_size, args.dropout)
    )

    if resume_ckpt is not None and not arch_overridden:
        cfg = GPTConfig.from_dict(resume_ckpt["config"])
        cfg.vocab_size = vocab_size
    else:
        defaults = GPTConfig()
        cfg = GPTConfig(
            vocab_size=vocab_size,
            n_embd=args.n_embd if args.n_embd is not None else defaults.n_embd,
            n_head=args.n_head if args.n_head is not None else defaults.n_head,
            n_layer=args.n_layer if args.n_layer is not None else defaults.n_layer,
            block_size=args.block_size if args.block_size is not None else defaults.block_size,
            dropout=args.dropout if args.dropout is not None else defaults.dropout,
        )

    model = StanoGPT(cfg).to(device)
    tokens_per_step = args.batch_size * args.grad_accum * cfg.block_size
    print(
        f"Config: embd {cfg.n_embd} | heads {cfg.n_head} (head {cfg.head_size}) | "
        f"layers {cfg.n_layer} | block {cfg.block_size} | vocab {cfg.vocab_size} | "
        f"dropout {cfg.dropout}"
    )
    print(f"Parameters: {model.num_params():,}")
    print(
        f"Data: {train_data.size:,} train / {val_data.size:,} val tokens | "
        f"{tokens_per_step:,} tokens/step | "
        f"{train_data.size / tokens_per_step:,.0f} steps/epoch"
    )

    optimizer = torch.optim.AdamW(
        param_groups(model, args.weight_decay),
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    best_val = float("inf")

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"], strict=True)
        if "optimizer" in resume_ckpt:
            try:
                optimizer.load_state_dict(resume_ckpt["optimizer"])
            except (ValueError, KeyError):
                print("Optimizer state incompatible; starting optimiser fresh.")
        start_step = int(resume_ckpt.get("step", 0))
        best_val = float(resume_ckpt.get("best_val") or resume_ckpt.get("val_loss") or "inf")
        print(f"Resumed from step {start_step} (best val {best_val:.4f})")

    # --------------------------------------------------------------- batches
    block = cfg.block_size
    rng = np.random.default_rng(args.seed)

    def get_batch(data, source_rng=None):
        source_rng = source_rng or rng
        hi = len(data) - block - 1
        if hi <= 0:
            raise SystemExit("Dataset too small for this block size")
        ix = source_rng.integers(0, hi, size=args.batch_size)
        x = np.stack([data[i : i + block] for i in ix]).astype(np.int64)
        y = np.stack([data[i + 1 : i + 1 + block] for i in ix]).astype(np.int64)
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )

    eval_rng = np.random.default_rng(args.seed + 1)
    eval_batches = [get_batch(val_data, eval_rng) for _ in range(args.eval_iters)]

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        total = 0.0
        for xb, yb in eval_batches:
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss, _ = model(xb, yb)
            total += loss.item()
        model.train()
        return total / len(eval_batches)

    # ----------------------------------------------------------------- train
    model.train()
    t_start = time.time()
    tokens_seen = 0
    step = start_step
    train_loss = float("nan")

    for step in range(start_step, args.max_iters):
        lr = lr_at(step, args.max_iters, args.lr, args.warmup, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)

        for _ in range(args.grad_accum):
            xb, yb = get_batch(train_data)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss, _ = model(xb, yb)
                scaled = loss / args.grad_accum
            scaler.scale(scaled).backward()
            tokens_seen += xb.numel()

        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        scaler.step(optimizer)
        scaler.update()
        train_loss = loss.item()

        if (step + 1) % args.eval_interval == 0 or step == start_step:
            val_loss = evaluate()
            elapsed = time.time() - t_start
            steps_done = step + 1 - start_step
            ms_step = elapsed / max(steps_done, 1) * 1000
            tok_s = tokens_seen / max(elapsed, 1e-9)
            eta = (args.max_iters - step - 1) * ms_step / 1000
            print(
                f"step {step+1:6d} | train {train_loss:.4f} | val {val_loss:.4f} | "
                f"lr {lr:.2e} | {ms_step:.0f} ms/step | {tok_s:,.0f} tok/s | "
                f"{elapsed/60:.1f} min | eta {eta/60:.1f} min",
                flush=True,
            )

            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    ckpt_path, model, tokenizer_json, step + 1,
                    val_loss=val_loss, best_val=best_val, optimizer=optimizer,
                )

        if args.time_budget > 0 and (time.time() - t_start) >= args.time_budget:
            print(f"Time budget {args.time_budget:.0f}s reached at step {step+1}")
            break

    total_time = time.time() - t_start
    final_val = evaluate()
    best_val = min(best_val, final_val)
    save_checkpoint(
        ckpt_path, model, tokenizer_json, step + 1,
        val_loss=final_val, best_val=best_val, optimizer=optimizer,
    )

    steps_done = max(step + 1 - start_step, 1)
    elapsed = max(total_time, 1e-9)
    print("")
    print(f"Done: {steps_done:,} steps in {total_time/60:.1f} min")
    print(f"Throughput: {tokens_seen/elapsed:,.0f} tokens/s | {elapsed/steps_done*1000:.0f} ms/step")
    print(f"Final val loss: {final_val:.4f} | best: {best_val:.4f}")
    print(f"Saved: {ckpt_path}")

    if not args.no_sample:
        model.eval()
        prompt = "The computer"
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if ids:
            ctx = torch.tensor([ids], dtype=torch.long, device=device)
            _, out = model.generate(ctx, 120, temperature=0.8, top_k=40)
            print("\nSample:\n" + prompt + tokenizer.decode(out))

    print("\nChat:  python chat.py")


if __name__ == "__main__":
    main()
