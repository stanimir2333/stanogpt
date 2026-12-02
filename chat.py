import torch
import torch.nn as nn
from torch.nn import functional as F
from pathlib import Path

# ==========================================
# DEVICE
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"

print(f"Loading StanoGPT on {device}...")

if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ==========================================
# CHECKPOINT
# ==========================================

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

required_keys = ["model", "stoi", "itos", "config"]

for key in required_keys:
    if key not in checkpoint:
        raise ValueError(f"Checkpoint missing key: {key}")

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]
state = checkpoint["model"]
config = checkpoint["config"]

# ==========================================
# CONFIGURATION
# ==========================================

vocab_size = config["vocab_size"]
n_embd = config["n_embd"]
n_head = config["n_head"]
n_layer = config["n_layer"]
block_size = config["block_size"]
dropout = config.get("dropout", 0.0)

if n_embd % n_head != 0:
    raise ValueError(
        "Invalid configuration: n_embd must divide by n_head."
    )

if vocab_size != len(stoi):
    raise ValueError("Vocabulary size does not match tokenizer.")

if vocab_size != len(itos):
    raise ValueError("Invalid reverse tokenizer.")

if any(itos.get(i) != ch for ch, i in stoi.items()):
    raise ValueError("Tokenizer mappings do not match.")

print("\nModel configuration:")
print(f"Parameters: {sum(p.numel() for p in state.values()):,}")
print(f"Embedding: {n_embd}")
print(f"Heads: {n_head}")
print(f"Layers: {n_layer}")
print(f"Context: {block_size}")
print(f"Vocabulary: {vocab_size}")

# ==========================================
# MULTI-HEAD ATTENTION
# ==========================================

class MultiHeadAttention(nn.Module):

    def __init__(self):
        super().__init__()

        head_size = n_embd // n_head

        self.n_head = n_head
        self.head_size = head_size

        self.qkv = nn.Linear(
            n_embd,
            3 * n_embd,
            bias=False
        )

        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, T, C = x.shape

        qkv = self.qkv(x)

        qkv = qkv.view(
            B,
            T,
            3,
            self.n_head,
            self.head_size
        )

        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=True
        )

        out = out.transpose(1, 2).contiguous()
        out = out.view(B, T, C)

        out = self.proj(out)

        return self.dropout(out)

# ==========================================
# FEED FORWARD
# ==========================================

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

# ==========================================
# TRANSFORMER BLOCK
# ==========================================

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

# ==========================================
# STANOGPT
# ==========================================

class StanoGPT(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            n_embd
        )

        self.position_embedding = nn.Embedding(
            block_size,
            n_embd
        )

        self.blocks = nn.Sequential(
            *[Block() for _ in range(n_layer)]
        )

        self.ln = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(
            n_embd,
            vocab_size
        )

    def forward(self, idx):

        B, T = idx.shape

        if T > block_size:
            raise ValueError("Input exceeds context size.")

        tok = self.token_embedding(idx)

        pos = self.position_embedding(
            torch.arange(T, device=idx.device)
        )

        x = tok + pos
        x = self.blocks(x)
        x = self.ln(x)

        return self.lm_head(x)

# ==========================================
# LOAD MODEL
# ==========================================

print("\nBuilding model...")

model = StanoGPT()

model.load_state_dict(
    state,
    strict=True
)

model = model.to(device)
model.eval()

print("StanoGPT loaded successfully!")
print(f"Device: {device}")

if "step" in checkpoint:
    print(f"Training step: {checkpoint['step']}")

if "val_loss" in checkpoint:
    print(f"Validation loss: {checkpoint['val_loss']:.4f}")

# ==========================================
# TEXT GENERATION
# ==========================================

def generate(prompt, max_tokens=300, temperature=0.8):

    ids = [
        stoi[ch]
        for ch in prompt
        if ch in stoi
    ]

    if not ids:
        print("[No known characters in prompt]")
        return ""

    context = torch.tensor(
        [ids],
        dtype=torch.long,
        device=device
    )

    generated_text = ""

    with torch.inference_mode():

        for _ in range(max_tokens):

            context_cond = context[:, -block_size:]

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(context_cond)

            logits = logits[:, -1, :].float()

            logits = logits / max(temperature, 0.01)

            probs = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probs,
                num_samples=1
            )

            context = torch.cat(
                (context, next_token),
                dim=1
            )

            char = itos[next_token.item()]

            generated_text += char

            print(
                char,
                end="",
                flush=True
            )

    print()

    return generated_text

# ==========================================
# CHAT INTERFACE
# ==========================================

print("\n========================")
print("       STANOGPT V2")
print("========================")

print("Type 'exit' to quit.")
print("Type '/temp 0.8' to change temperature.")
print("Type '/tokens 500' to change response length.")
print("Type '/info' to show model information.\n")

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

            temperature = max(
                0.01,
                min(temperature, 5.0)
            )

            print(f"Temperature: {temperature}")
            continue

        if prompt.startswith("/tokens "):

            max_tokens = int(prompt.split()[1])

            max_tokens = max(
                1,
                min(max_tokens, 2000)
            )

            print(f"Max tokens: {max_tokens}")
            continue

        if prompt == "/info":

            print(f"Device: {device}")
            print(f"Vocabulary: {vocab_size}")
            print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
            print(f"Context size: {block_size}")
            print(f"Temperature: {temperature}")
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