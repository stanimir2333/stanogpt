
import torch
import torch.nn as nn
from torch.nn import functional as F
from pathlib import Path

# Hardware
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Training on {device}")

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

# Model settings
batch_size = 16
block_size = 256
max_iters = 10000
eval_interval = 500
learning_rate = 2e-4

n_embd = 192
n_head = 6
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

    x = torch.stack([
        source[i:i + block_size] for i in ix
    ])

    y = torch.stack([
        source[i + 1:i + block_size + 1] for i in ix
    ])

    return x.to(device), y.to(device)


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        weights = q @ k.transpose(-2, -1)
        weights *= k.shape[-1] ** -0.5

        weights = weights.masked_fill(
            self.mask[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        return weights @ self.value(x)


class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()

        head_size = n_embd // n_head

        self.heads = nn.ModuleList([
            Head(head_size) for _ in range(n_head)
        ])

        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        return self.dropout(self.proj(out))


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

        pos = self.position_embedding(
            torch.arange(T, device=idx.device)
        )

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

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)

            idx = torch.cat((idx, next_token), dim=1)

        return idx


# Create model
model = StanoGPT().to(device)

print("Parameters:", sum(p.numel() for p in model.parameters()))

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

# Training
model.train()

for step in range(max_iters):
    xb, yb = get_batch(train_data)

    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % eval_interval == 0:
        print(f"Step {step}: loss = {loss.item():.4f}")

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
