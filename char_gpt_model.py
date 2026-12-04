import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k, q = self.key(x), self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5            # scale by 1/sqrt(head_size)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))   # no peeking into the future
        wei = self.dropout(F.softmax(wei, dim=-1))
        return wei @ self.value(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, num_heads, head_size, block_size, dropout):
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.sa = MultiHeadAttention(n_embd, n_head, n_embd // n_head, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
        return self.lm_head(self.ln_f(self.blocks(x)))

    @torch.no_grad()
    def generate_stream(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Yield the ids of the new tokens one by one.
        temperature < 1 -> safer / more repetitive text, > 1 -> more random text.
        top_k = only sample among the k most likely next characters (None = all)."""
        for _ in range(max_new_tokens):
            logits = self(idx[:, -self.block_size:])[:, -1, :]           # scores for the next character
            if temperature <= 0:                                         # 0 = always the single best character
                idx_next = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                idx_next = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            yield idx_next.item()


class CharGPT:
    """Loads gpt_shakespeare.pt and turns prompts into generated text."""

    def __init__(self, path="gpt_shakespeare.pt", device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(path, map_location="cpu")
        c = ckpt["config"]


        self.model = GPTLanguageModel(c["vocab_size"], c["n_embd"], c["n_head"], c["n_layer"],
                                      c["block_size"], c["dropout"])
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()
        self.chars = ckpt["chars"]
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.info = {"params": sum(p.numel() for p in self.model.parameters()),
                     "val_loss": ckpt.get("val_loss"), "train_loss": ckpt.get("train_loss"),
                     "steps": ckpt.get("steps"), "block_size": c["block_size"]}



    def encode_prompt(self, prompt):

        """Returns (ids, unknown_characters). Characters that were never seen in training are dropped."""
        unknown = sorted({ch for ch in prompt if ch not in self.stoi})
        ids = [self.stoi[ch] for ch in prompt if ch in self.stoi]
        
        return ids, unknown

    def stream(self, prompt="", max_new_tokens=500, temperature=1.0, top_k=None, seed=None):
        """Yield the generated characters one by one (the prompt itself is not repeated)."""
        
        if seed is not None:
            torch.manual_seed(seed)
        ids, _ = self.encode_prompt(prompt)
        if not ids:                       # empty prompt -> start with the newline character, like the notebook
            ids = [self.stoi.get("\n", 0)]
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        for token in self.model.generate_stream(idx, max_new_tokens, temperature, top_k):
            yield self.itos[token]
