"""Minimal GPT-2 (124M) forward pass, weights loaded straight from the official
safetensors file. Deliberately independent of transformers so the baseline is
reproducible with only torch + tokenizers + safetensors.

Config: n_layer 12, n_embd 768, n_head 12, n_positions 1024, vocab 50257.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

GPT2_DIR = r"F:\1231\gpt2-beater\data\gpt2"


class GPT2Ref(nn.Module):
    def __init__(self, n_layer=12, n_embd=768, n_head=12, n_positions=1024, vocab=50257,
                 eps=1e-5):
        super().__init__()
        self.n_layer, self.n_embd, self.n_head = n_layer, n_embd, n_head
        self.n_positions = n_positions
        self.eps = eps
        self.wte = nn.Embedding(vocab, n_embd)
        self.wpe = nn.Embedding(n_positions, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, eps) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd, eps=eps)
        self.head = nn.Linear(n_embd, vocab, bias=False)

    @classmethod
    def from_pretrained(cls, path=None, device="cuda", dtype=torch.float32):
        path = path or os.path.join(GPT2_DIR, "model.safetensors")
        m = cls()
        sd = {}
        with safe_open(path, framework="pt") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
        # map HF names -> our names
        mapped = {}
        mapped["wte.weight"] = sd["wte.weight"]
        mapped["wpe.weight"] = sd["wpe.weight"]
        mapped["ln_f.weight"] = sd["ln_f.weight"]
        mapped["ln_f.bias"] = sd["ln_f.bias"]
        mapped["head.weight"] = sd["wte.weight"]        # tied
        for i in range(m.n_layer):
            p = f"h.{i}."
            mapped[f"blocks.{i}.ln_1.weight"] = sd[p + "ln_1.weight"]
            mapped[f"blocks.{i}.ln_1.bias"] = sd[p + "ln_1.bias"]
            mapped[f"blocks.{i}.ln_2.weight"] = sd[p + "ln_2.weight"]
            mapped[f"blocks.{i}.ln_2.bias"] = sd[p + "ln_2.bias"]
            mapped[f"blocks.{i}.c_attn_w"] = sd[p + "attn.c_attn.weight"]
            mapped[f"blocks.{i}.c_attn_b"] = sd[p + "attn.c_attn.bias"]
            mapped[f"blocks.{i}.c_proj_w"] = sd[p + "attn.c_proj.weight"]
            mapped[f"blocks.{i}.c_proj_b"] = sd[p + "attn.c_proj.bias"]
            mapped[f"blocks.{i}.c_fc_w"] = sd[p + "mlp.c_fc.weight"]
            mapped[f"blocks.{i}.c_fc_b"] = sd[p + "mlp.c_fc.bias"]
            mapped[f"blocks.{i}.c_mlp_w"] = sd[p + "mlp.c_proj.weight"]
            mapped[f"blocks.{i}.c_mlp_b"] = sd[p + "mlp.c_proj.bias"]
        missing, unexpected = m.load_state_dict(mapped, strict=False)
        assert not missing, f"missing {missing[:5]}"
        return m.to(device=device, dtype=dtype).eval()

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)[None]
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.head(x)
        if targets is None:
            return logits
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1), reduction="mean"
        )


class Block(nn.Module):
    def __init__(self, n_embd, n_head, eps):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd, eps=eps)
        self.ln_2 = nn.LayerNorm(n_embd, eps=eps)
        self.n_head = n_head
        self.c_attn_w = nn.Parameter(torch.empty(n_embd, 3 * n_embd))
        self.c_attn_b = nn.Parameter(torch.empty(3 * n_embd))
        self.c_proj_w = nn.Parameter(torch.empty(n_embd, n_embd))
        self.c_proj_b = nn.Parameter(torch.empty(n_embd))
        self.c_fc_w = nn.Parameter(torch.empty(n_embd, 4 * n_embd))
        self.c_fc_b = nn.Parameter(torch.empty(4 * n_embd))
        self.c_mlp_w = nn.Parameter(torch.empty(4 * n_embd, n_embd))
        self.c_mlp_b = nn.Parameter(torch.empty(n_embd))

    @property
    def attn(self):
        return self

    @property
    def mlp(self):
        return self

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln_1(x)
        qkv = h @ self.c_attn_w + self.c_attn_b
        q, k, v = qkv.split(C, dim=2)
        nh = self.n_head
        q = q.view(B, T, nh, C // nh).transpose(1, 2)
        k = k.view(B, T, nh, C // nh).transpose(1, 2)
        v = v.view(B, T, nh, C // nh).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, C)
        x = x + (y @ self.c_proj_w + self.c_proj_b)
        h = self.ln_2(x)
        h = h @ self.c_fc_w + self.c_fc_b
        h = 0.5 * h * (1.0 + torch.tanh(0.7978845608028654 * (h + 0.044715 * h * h * h)))
        h = h @ self.c_mlp_w + self.c_mlp_b
        return x + h


def build_gpt2_tokenizer(vocab=None, merges=None):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    vocab = vocab or os.path.join(GPT2_DIR, "vocab.json")
    merges = merges or os.path.join(GPT2_DIR, "merges.txt")
    t = Tokenizer(models.BPE.from_file(vocab, merges))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    t.decoder = decoders.ByteLevel()
    return t


if __name__ == "__main__":
    m = GPT2Ref.from_pretrained(device="cpu")
    n = sum(p.numel() for p in m.parameters())
    print("params:", f"{n:,}")
    t = build_gpt2_tokenizer()
    txt = "The capital of France is Paris, and the river that runs through it is the Seine."
    ids = t.encode(txt).ids
    print("ids:", ids)
    x = torch.tensor([ids])
    loss = m(x[:, :-1], x[:, 1:])
    print("loss on a memorizable sentence:", float(loss))
