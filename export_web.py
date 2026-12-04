"""Export stanogpt.pth into files a static web page can load.

    python export_web.py                 # uses stanogpt.pth
    python export_web.py other.pth

Writes web/model.bin (raw little-endian float32, no pickle), web/model.json
(config + tensor offsets) and a copy of the checkpoint's BPE tokenizer at
web/tokenizer.json. The original checkpoint is only read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from model import build_model, load_checkpoint

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "web"


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a checkpoint for the web UI")
    ap.add_argument("checkpoint", nargs="?", default=str(BASE_DIR / "stanogpt.pth"))
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ckpt = load_checkpoint(Path(args.checkpoint))
    if "model" not in ckpt or "config" not in ckpt:
        raise SystemExit("Not a StanoGPT checkpoint (missing model/config).")
    if not ckpt.get("tokenizer"):
        raise SystemExit("Checkpoint has no BPE tokenizer; rebuild it with prep.py.")

    model = build_model(ckpt)
    state = model.state_dict()

    blob = bytearray()
    tensors: dict[str, dict] = {}
    seen: dict[int, str] = {}

    for name, tensor in state.items():
        data = tensor.detach().to(torch.float32).cpu().contiguous()
        ptr = data.data_ptr()
        if ptr in seen:
            first = tensors[seen[ptr]]
            tensors[name] = {"offset": first["offset"], "shape": first["shape"]}
            continue
        seen[ptr] = name
        tensors[name] = {
            "offset": len(blob),
            "shape": list(data.shape),
        }
        blob += data.numpy().astype("<f4", copy=False).tobytes()

    (out / "model.bin").write_bytes(bytes(blob))

    cfg = dict(ckpt["config"])
    manifest = {
        "format": "stanogpt-web-v1",
        "dtype": "float32",
        "byteLength": len(blob),
        "params": sum(p.numel() for p in model.parameters()),
        "config": cfg,
        "step": ckpt.get("step"),
        "val_loss": ckpt.get("val_loss"),
        "special": {"endoftext": 0},
        "tensors": tensors,
    }
    (out / "model.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "tokenizer.json").write_text(ckpt["tokenizer"], encoding="utf-8")

    print(f"params: {manifest['params']:,}")
    print(f"tensors: {len(tensors)} ({len(seen)} unique)")
    print(f"model.bin: {len(blob) / 1e6:.1f} MB")
    print(f"config: {cfg}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
