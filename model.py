"""
GPT From Your Own Layers: Tiny Shakespeare

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_data
import os
import tempfile
import urllib.request
import torch

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

def load_data(train_frac=0.9):
    """Return (chars, encode, decode, train_data, val_data) for Tiny Shakespeare, one id per character."""
    if not (0.0 <= train_frac <= 1.0):
        raise ValueError(f"train_frac must be between 0.0 and 1.0, got {train_frac}")
    
    cache_path = os.path.join(tempfile.gettempdir(), "tinyshakespeare.txt")
    if not os.path.exists(cache_path):
        tmp_path = f"{cache_path}.{os.getpid()}.tmp"
        try:
            urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, tmp_path)
            os.replace(tmp_path, cache_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    
    with open(cache_path, "r", encoding="utf-8") as f:
        text = f.read()

    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    encode = lambda s: [stoi[c] for c in s]
    decode = lambda ids: "".join(itos[i] for i in ids)

    data = torch.tensor(encode(text), dtype=torch.long)
    split_idx = int(train_frac * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    return chars, encode, decode, train_data, val_data

# Step 2 - get_batch
import torch

def get_batch(data, block_size, batch_size, generator=None):
    """Random (batch_size, block_size) chunks x of data and their next-token targets y."""
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    # first block sized chars
    x = torch.stack([data[i:i+block_size] for i in ix])
    # target, so offset by one
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])

    return x, y

# Step 3 - BigramLanguageModel
import torch
import torch.nn as nn
import torch.nn.functional as F

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        """One embedding table: row i holds the logits for the token after token i."""
        super().__init__() 
        # each token directly predicts logits for next token from lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        """Return (logits of shape (B, T, vocab_size), loss or None)."""
        # idx and targets both shape (B, T) tensor of ints
        logits = self.token_embedding_table(idx) # (B, T, C)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)

            loss = F.cross_entropy(logits, targets)
        return (logits, loss)

# Step 4 - generate
import torch
import torch.nn.functional as F

def generate(model, idx, max_new_tokens, block_size, generator=None):
    """Append max_new_tokens sampled tokens to idx (B, T), cropping the context to block_size."""
    # idx is shape (B, T) of indices in current context

    for _ in range(max_new_tokens): 
        # crop index
        idx_cond = idx[:, -block_size:]
        # get preds
        logits, _ = model(idx_cond)
        # only last time step
        logits = logits[:, -1, :] # shape (B, C)
        # softmax
        probs = F.softmax(logits, dim=-1) # still shape (B, C)
        # sample from dist
        idx_next = torch.multinomial(probs, num_samples=1, generator=generator)
        # append sampled index to running seq
        idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
    
    return idx

# Step 5 - train
import torch

def train(model, data, block_size, batch_size, steps, lr=1e-3, generator=None):
    """AdamW training on random batches; returns each step's loss as a float."""
    optimizer =torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []

    for _ in range(steps):
        # sample batch
        xb, yb = get_batch(data, block_size, batch_size, generator)

        # eval loss
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return losses

# Step 6 - estimate_loss
import torch

def estimate_loss(model, splits, block_size, batch_size, eval_iters, generator=None):
    """Mean loss over eval_iters batches for each named split, in evaluation mode, as floats."""
    output = {}
    model.eval()
    for split_name, split_data in splits.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split_data, block_size, batch_size, generator)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        output[split_name] = losses.mean().item()
    model.train()
    return output

# Step 7 - average_past
import torch
import torch.nn.functional as F

def average_past(x):
    """Position t of the output is the mean of x[:, :t + 1], computed with a masked softmax and a matrix multiply."""
    _, T, _ = x.shape # (B, T, C)
    # position (t, s) valid if s <= t, a past token
    mask = torch.tril(torch.ones(T, T))
    weights = torch.zeros((T,T))
    # mask future positions as -inf
    weights = weights.masked_fill(mask == 0, float('-inf')) 
    # adjust weights to 1 / (t + 1) for non-masked, 0 for masked
    weights = F.softmax(weights, dim=-1)

    return weights @ x # (T, T) @ (B, T, C) -> (B, T, C)

# Step 8 - Head
import torch
import torch.nn as nn
import torch.nn.functional as F

class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout=0.0):
        """key, query and value projections, a registered tril buffer, and dropout on the attention weights."""
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)


    def forward(self, x):
        """(B, T, n_embd) -> (B, T, head_size): scaled, causally masked attention."""
        _, T, _ = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        weights = q @ k.transpose(-2, -1) * self.head_size ** -0.5
        weights = weights.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        return weights @ v

# Step 9 - MultiHeadAttention
import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, n_embd, block_size, dropout=0.0):
        """num_heads Heads in an nn.ModuleList, a projection back to n_embd, and dropout."""
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)
        

    def forward(self, x):
        """Concatenate the heads' outputs, project, dropout."""
        output = torch.cat([h(x) for h in self.heads], dim=-1) # (B, T, head_size * num_heads)
        output = self.proj(output) # (B, T, n_embd)
        output = self.dropout(output)

        return output

# Step 10 - FeedForward
import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout=0.0):
        """Linear(n_embd, 4 n_embd) -> ReLU -> Linear(4 n_embd, n_embd) -> Dropout, as self.net."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
            )

    def forward(self, x):
        return self.net(x)

# Step 11 - LayerNorm
import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        """Learnable gamma (ones) and beta (zeros) of shape (dim,)."""
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        """Normalize each vector along the last dimension, then scale and shift."""
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        xhat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * xhat + self.beta

# Step 12 - Block
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        """Multi-head attention with n_head heads of n_embd // n_head, a feed-forward layer, and two layer norms."""
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size, n_embd, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = LayerNorm(n_embd)
        self.ln2 = LayerNorm(n_embd)

    def forward(self, x):
        """Pre-norm residual: x + sa(ln1(x)), then x + ffwd(ln2(x))."""
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# Step 13 - GPTLanguageModel
import torch
import torch.nn as nn
import torch.nn.functional as F

class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout=0.0):
        """Token and position embeddings, n_layer Blocks, a final LayerNorm and a linear head."""
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        """Return (logits of shape (B, T, vocab_size), loss or None), like the bigram model."""
        B, T = idx.shape
        tok_embd = self.token_embedding_table(idx) # (B, T, n_embd)
        pos_embd = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )  # (T, n_embd)
        x = tok_embd + pos_embd # (B, T, n_embd)
        x = self.blocks(x) # (B, T, n_embd)
        x = self.ln_f(x) # ()
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))

        return logits, loss

