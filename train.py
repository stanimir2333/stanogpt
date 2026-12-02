import time
import torch
import torch.nn as nn
from torch.nn import functional as F
from pathlib import Path

# Hardware
device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"
print(f"Training on {device} (AMP: {use_amp})")

# File paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "input.txt"
CHECKPOINT_PATH = BASE_DIR / "stanogpt.pth"

# Load data
with open(DATA_PATH, "r", encoding="utf-8") as f:
    text = f.read()

if len(text) < 200:
    raise ValueError("input.txt is too small!")

# Character tokenizer
chars = sorted(set(text))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}


def encode(s):
    return [stoi[c] for c in s if c in stoi]


def decode(ids):
    return "".join(itos[int(i)] for i in ids)


data = torch.tensor(encode(text), dtype=torch.long)

# Train / validation split
split = int(0.9 * len(data))
train_data = data[:split]
val_data = data[split:]

# Model & training settings
batch_size = 16
grad_accum_steps = 1
block_size = 512
max_iters = 15000
eval_interval = 500
learning_rate = 2e-4

n_embd = 208
n_head = 8
n_layer = 6
dropout = 0.1

assert n_embd % n_head == 0


def get_batch(source):
    if len(source) <= block_size:
        raise ValueError("Training data is too short!")

    ix = torch.randint(
        len(source) - block_size,
        (batch_size,)
    )

    x = torch.stack([source[i:i + block_size] for i in ix])
    y = torch.stack([source[i + 1:i + block_size + 1] for i in ix])

    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()

        head_size = n_embd // n_head

        self.n_head = n_head
        self.head_size = head_size

        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        qkv = self.qkv(x)
        qkv = qkv.view(B, T, 3, self.n_head, self.head_size)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=dropout if self.training else 0.0,
            is_causal=True
        )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)

        return self.dropout(out)


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self):
        super().__init__()

        self.attention = MultiHeadAttention()
        self.feed_forward = FeedForward()

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x


class StanoGPT(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)

        self.blocks = nn.Sequential(
            *[Block() for _ in range(n_layer)]
        )

        self.ln = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok = self.token_embedding(idx)
        pos = self.position_embedding(torch.arange(T, device=idx.device))

        x = tok + pos
        x = self.blocks(x)
        x = self.ln(x)

        logits = self.lm_head(x)
        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

        return logits, loss

    @torch.inference_mode()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits, _ = self(idx_cond)

            logits = logits[:, -1, :].float()
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)

            idx = torch.cat((idx, next_token), dim=1)

        return idx


# Create model & optimizer
model = StanoGPT().to(device)
print("Parameters:", sum(p.numel() for p in model.parameters()))

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

# Training
model.train()
start_time = time.time()

for step in range(max_iters):
    optimizer.zero_grad(set_to_none=True)

    for _ in range(grad_accum_steps):
        xb, yb = get_batch(train_data)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _, loss = model(xb, yb)
            scaled_loss = loss / grad_accum_steps

        scaler.scale(scaled_loss).backward()

    scaler.step(optimizer)
    scaler.update()

    if step % eval_interval == 0:
        elapsed = time.time() - start_time
        step_time = elapsed / max(step + 1, 1)
        print(f"Step {step}: loss = {loss.item():.4f} ({step_time*1000:.1f} ms/step)")

# Save checkpoint
checkpoint = {
    "model": model.state_dict(),
    "stoi": stoi,
    "itos": itos,
    "config": {
        "vocab_size": vocab_size,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_layer": n_layer,
        "block_size": block_size,
        "dropout": dropout,
    }
}

torch.save(checkpoint, CHECKPOINT_PATH)

# Verify checkpoint
saved = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

print("\nCheckpoint verification:")
print("Keys:", list(saved.keys()))
print("Config:", saved["config"])
print("Saved to:", CHECKPOINT_PATH)

assert "config" in saved
assert "model" in saved

print("\nTraining complete!")

# Generate sample
model.eval()
context = torch.zeros((1, 1), dtype=torch.long, device=device)
result = model.generate(context, 300)

print("\nGenerated text:")
print(decode(result[0].tolist()))