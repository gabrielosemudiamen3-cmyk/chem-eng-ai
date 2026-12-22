"""
mini_gpt.py - a GPT built from scratch in PyTorch (character-level).

Setup:
    pip install torch
Train:
    python mini_gpt.py train
Generate:
    python mini_gpt.py generate "Once upon a time"

Put any text you want it to learn in data.txt (books, your notes, code, etc.).
If data.txt is missing, tiny Shakespeare is downloaded.
"""
import os
import sys
import urllib.request
import torch
import torch.nn as nn
from torch.nn import functional as F

# ----------------------------- config ---------------------------------
device = "cuda" if torch.cuda.is_available() else (
    "mps" if torch.backends.mps.is_available() else "cpu")

if device == "cpu":   # small settings so it runs on a normal laptop
    batch_size, block_size = 32, 128
    n_embd, n_head, n_layer = 128, 4, 4
    max_iters = 3000
else:                 # bigger model for GPU
    batch_size, block_size = 64, 256
    n_embd, n_head, n_layer = 384, 6, 6
    max_iters = 5000

dropout = 0.2
learning_rate = 3e-4
eval_interval, eval_iters = 250, 50
CKPT = "mini_gpt.pt"
DATA = "data.txt"
torch.manual_seed(1337)

# ----------------------------- data -----------------------------------
if not os.path.exists(DATA):
    print("data.txt not found, downloading tiny Shakespeare...")
    url = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
           "master/data/tinyshakespeare/input.txt")
    urllib.request.urlretrieve(url, DATA)

text = open(DATA, encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: "".join(itos[i] for i in l)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# ----------------------------- model ----------------------------------
class SelfAttention(nn.Module):
    """Multi-head causal self-attention."""
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, n_head, C // n_head).transpose(1, 2)
        k = k.view(B, T, n_head, C // n_head).transpose(1, 2)
        v = v.view(B, T, n_head, C // n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
            nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
        self.attn, self.mlp = SelfAttention(), MLP()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.ln_f(self.blocks(x))
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])
            logits = logits[:, -1, :] / temperature
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


# ----------------------------- train ----------------------------------
@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train():
    model = GPT().to(device)
    print(f"device={device} | params={sum(p.numel() for p in model.parameters())/1e6:.2f}M "
          f"| vocab={vocab_size}")
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    for it in range(max_iters + 1):
        if it % eval_interval == 0:
            l = estimate_loss(model)
            print(f"step {it}: train {l['train']:.4f} | val {l['val']:.4f}")
            torch.save({"model": model.state_dict(), "chars": chars}, CKPT)
        x, y = get_batch("train")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    print("Done. Sample:\n")
    ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(decode(model.generate(ctx, 500)[0].tolist()))


def generate(prompt):
    ck = torch.load(CKPT, map_location=device)
    model = GPT().to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    ids = encode(prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    print(decode(model.generate(idx, 500)[0].tolist()))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "train":
        train()
    else:
        generate(sys.argv[2] if len(sys.argv) > 2 else "\n")