
import torch
import torch.nn as nn
from torch.nn import functional as F
from pathlib import Path

# =========================
# DEVICE AND CHECKPOINT
# =========================

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading StanoGPT on {device}...")

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "stanogpt.pth"

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

print("Checkpoint keys:", list(checkpoint.keys()))

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]
vocab_size = len(stoi)

state = checkpoint["model"]

# =========================
# CONFIGURATION
# =========================

if "config" in checkpoint:
    config = checkpoint["config"]

    n_embd = config["n_embd"]
    n_head = config["n_head"]
    n_layer = config["n_layer"]
    block_size = config["block_size"]
    dropout = config.get("dropout", 0.0)

else:
    print("Config missing. Detecting architecture from weights...")

    n_embd = state["token_embedding.weight"].shape[1]
    block_size = state["position_embedding.weight"].shape[0]

    layer_ids = {
        int(key.split(".")[1])
        for key in state
        if key.startswith("blocks.")
        and key.split(".")[1].isdigit()
    }

    if not layer_ids:
        raise ValueError("Could not detect transformer layers.")

    n_layer = max(layer_ids) + 1

    head_key = "blocks.0.attention.heads.0.key.weight"

    if head_key not in state:
        raise ValueError("Could not detect attention head size.")

    head_size = state[head_key].shape[0]
    n_head = n_embd // head_size

    dropout = 0.0

    print("Architecture detected from checkpoint.")

if n_embd % n_head != 0:
    raise ValueError("Invalid architecture: n_embd must divide by n_head.")

print("\nModel configuration:")
print(f"Embedding: {n_embd}")
print(f"Heads: {n_head}")
print(f"Layers: {n_layer}")
print(f"Context: {block_size}")
print(f"Vocabulary: {vocab_size}")


# =========================
# TRANSFORMER ARCHITECTURE
# =========================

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

        self.token_embedding = nn.Embedding(
            vocab_size, n_embd
        )

        self.position_embedding = nn.Embedding(
            block_size, n_embd
        )

        self.blocks = nn.Sequential(
            *[Block() for _ in range(n_layer)]
        )

        self.ln = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape

        tok = self.token_embedding(idx)

        pos = self.position_embedding(
            torch.arange(T, device=idx.device)
        )

        x = tok + pos
        x = self.blocks(x)
        x = self.ln(x)

        return self.lm_head(x)


# =========================
# LOAD TRAINED MODEL
# =========================

model = StanoGPT()

model.load_state_dict(state, strict=True)
model = model.to(device)
model.eval()

print("\nStanoGPT loaded successfully!")
print("Device:", device)


# =========================
# TEXT GENERATION
# =========================

def generate(prompt, max_tokens=300, temperature=0.8):

    ids = [stoi[c] for c in prompt if c in stoi]

    if not ids:
        ids = [0]

    context = torch.tensor(
        [ids],
        dtype=torch.long,
        device=device
    )

    generated_text = ""

    with torch.inference_mode():

        for _ in range(max_tokens):

            context_cond = context[:, -block_size:]

            logits = model(context_cond)
            logits = logits[:, -1, :]

            logits = logits / max(temperature, 0.01)

            probs = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(probs, 1)

            context = torch.cat(
                (context, next_token),
                dim=1
            )

            char = itos[next_token.item()]
            generated_text += char

            print(char, end="", flush=True)

    print()
    return generated_text


# =========================
# CHAT INTERFACE
# =========================

print("\n========================")
print("       STANOGPT")
print("========================")
print("Type 'exit' to quit.")
print("Type '/temp 0.8' to change temperature.")
print("Type '/tokens 500' to change response length.\n")

temperature = 0.8
max_tokens = 300

while True:
    try:
        prompt = input("You: ")

        if prompt.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not prompt.strip():
            continue

        if prompt.startswith("/temp "):
            temperature = float(prompt.split()[1])
            temperature = max(0.01, min(temperature, 5.0))
            print(f"Temperature: {temperature}")
            continue

        if prompt.startswith("/tokens "):
            max_tokens = int(prompt.split()[1])
            max_tokens = max(1, min(max_tokens, 2000))
            print(f"Max tokens: {max_tokens}")
            continue

        print("StanoGPT: ", end="", flush=True)

        generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )

        print()

    except (ValueError, IndexError):
        print("Invalid command or value.")

    except KeyboardInterrupt:
        print("\nGoodbye!")
        break
