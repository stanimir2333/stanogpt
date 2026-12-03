"""Shared StanoGPT architecture + checkpoint helpers.

Both train.py and chat.py import from here, so the two scripts can never drift
apart: any change to heads/embedding size/layers lands in this one file and is
picked up from the checkpoint config at load time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.nn import functional as F

CHECKPOINT_FORMAT = "stanogpt-bpe-v1"


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    n_embd: int = 256
    n_head: int = 8
    n_layer: int = 6
    block_size: int = 512
    dropout: float = 0.05

    def __post_init__(self):
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_embd <= 0 or self.n_layer <= 0 or self.block_size <= 1:
            raise ValueError("Invalid model dimensions")

    @property
    def head_size(self) -> int:
        return self.n_embd // self.n_head

    @classmethod
    def from_dict(cls, raw: dict) -> "GPTConfig":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in known})


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_size = cfg.head_size
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, past=None, use_cache: bool = False):
        B, T, C = x.shape

        qkv = self.qkv(x)
        qkv = qkv.view(B, T, 3, self.n_head, self.head_size)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=past is None and T > 1,
        )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.dropout(self.proj(out))

        return out, ((k, v) if use_cache else None)


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attention = MultiHeadAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.feed_forward = FeedForward(cfg)

    def forward(self, x, past=None, use_cache: bool = False):
        attn, present = self.attention(self.ln1(x), past=past, use_cache=use_cache)
        x = x + attn
        x = x + self.feed_forward(self.ln2(x))
        return x, present


class StanoGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying: one 1M-parameter matrix instead of two.
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("net.2.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / (2 * cfg.n_layer) ** 0.5)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, past=None, use_cache: bool = False):
        B, T = idx.shape
        offset = past[0][0].size(2) if past is not None else 0

        if offset + T > self.cfg.block_size:
            raise ValueError(
                f"Context length {offset + T} exceeds block_size {self.cfg.block_size}"
            )

        tok = self.token_embedding(idx)
        pos = self.position_embedding(
            torch.arange(offset, offset + T, device=idx.device)
        )
        x = self.drop(tok + pos)

        presents = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            x, present = block(x, past=None if past is None else past[i], use_cache=use_cache)
            if use_cache:
                presents.append(present)

        x = self.ln(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        return logits, loss, presents

    @staticmethod
    def _repeat_penalty(logits, idx, penalty: float):
        for b in range(idx.size(0)):
            ids = torch.unique(idx[b])
            prev = logits[b, ids]
            logits[b, ids] = torch.where(prev < 0, prev * penalty, prev / penalty)
        return logits

    @torch.inference_mode()
    def generate(
        self,
        idx,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        repetition_penalty: float = 1.0,
        on_token=None,
    ):
        """Sample with a KV cache: one token per forward pass instead of 512."""
        self.eval()
        bs = self.cfg.block_size

        logits, _, past = self(idx[:, -bs:], use_cache=True)
        new_tokens = []

        for _ in range(max_new_tokens):
            step_logits = logits[:, -1, :].float()

            if repetition_penalty and repetition_penalty != 1.0:
                step_logits = self._repeat_penalty(step_logits, idx, repetition_penalty)

            step_logits = step_logits / max(temperature, 1e-2)

            if top_k and 0 < top_k < step_logits.size(-1):
                kth = torch.topk(step_logits, top_k, dim=-1).values[:, [-1]]
                step_logits = step_logits.masked_fill(step_logits < kth, -float("inf"))

            probs = F.softmax(step_logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, nxt), dim=1)
            token = int(nxt[0, 0])
            new_tokens.append(token)

            if on_token is not None:
                on_token(token)

            # Cache cannot grow past block_size, so re-prefill from the tail.
            if idx.size(1) + 1 >= bs:
                logits, _, past = self(idx[:, -bs:], use_cache=True)
            else:
                logits, _, past = self(nxt, past=past, use_cache=True)

        return idx, new_tokens


def param_groups(model: nn.Module, weight_decay: float):
    """No weight decay on LayerNorm / biases / embeddings."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2 and not name.endswith(("token_embedding.weight", "position_embedding.weight")):
            decay.append(param)
        else:
            no_decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def save_checkpoint(
    path,
    model: StanoGPT,
    tokenizer_json: Optional[str],
    step: int,
    val_loss: Optional[float] = None,
    best_val: Optional[float] = None,
    optimizer=None,
) -> Path:
    path = Path(path)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "model": model.state_dict(),
        "config": asdict(model.cfg),
        "steps": step,
        "step": step,
        "val_loss": val_loss,
        "best_val": best_val,
        "tokenizer": tokenizer_json,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()

    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(path, map_location="cpu") -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=map_location, weights_only=True)


def is_legacy_checkpoint(ckpt: dict) -> bool:
    return "tokenizer" not in ckpt or "stoi" in ckpt


def build_model(ckpt: dict) -> StanoGPT:
    cfg = GPTConfig.from_dict(ckpt["config"])
    model = StanoGPT(cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    return model
