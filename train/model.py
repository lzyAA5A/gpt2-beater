"""Llama-style decoder-only LM, ~83.5M params (config below), from scratch.

dim 640 / 14 layers / 10 heads / 4 kv-heads / SwiGLU 1728 / vocab 32768 tied.
Design notes:
  * RMSNorm (no bias anywhere), RoPE (split-half), GQA, SwiGLU, tied embedding.
  * F.scaled_dot_product_attention(is_causal=True) -> flash/mem-efficient kernel.
  * chunked cross entropy so [B,T,vocab] logits are never materialized whole
    (this is what made seq 2048/4096 fit in 8 GB on the previous project).
  * optional KV cache for generation.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    dim: int = 640
    n_layer: int = 14
    n_head: int = 10
    n_kv_head: int = 5            # 10/5 -> GQA ratio 2 (n_head must be divisible by n_kv_head)
    hidden: int = 1728          # SwiGLU inner dim
    vocab: int = 32768
    seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_emb: bool = True
    dropout: float = 0.0

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_head


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # compute in fp32 for stability, cast back
        dt = x.dtype
        x32 = x.float()
        var = x32.pow(2).mean(-1, keepdim=True)
        y = x32 * torch.rsqrt(var + self.eps)
        return (y * self.weight.float()).to(dt)


def build_rope(seq_len: int, head_dim: int, theta: float, device=None, dtype=torch.float32):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)                       # [T, head_dim/2]
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, D] (split-half pairing)."""
    T = x.shape[-2]
    c = cos[:T].unsqueeze(0).unsqueeze(0)             # [1,1,T,D/2]
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x.chunk(2, dim=-1)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.cat((out1, out2), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.dim, cfg.n_head * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * cfg.head_dim, cfg.dim, bias=False)

    def _kv(self, x, cos, sin, n_head):
        B, T, _ = x.shape
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        k = apply_rope(k, cos, sin)
        rep = n_head // self.n_kv_head
        if rep > 1:
            k = k[:, :, None].expand(-1, -1, rep, -1, -1).reshape(B, self.n_kv_head * rep, T, self.head_dim)
            v = v[:, :, None].expand(-1, -1, rep, -1, -1).reshape(B, self.n_kv_head * rep, T, self.head_dim)
        return k, v

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k, v = self._kv(x, cos, sin, self.n_head)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        y = y.transpose(1, 2).reshape(B, T, self.n_head * self.head_dim)
        return self.o_proj(y)

    def forward_cached(self, x, cos, sin, kcache, vcache, pos):
        """Incremental decode. kcache/vcache: THIS block's [B, n_kv, maxT, head_dim].

        The buffers must be per block. With one shared buffer every layer
        overwrites the history of the previous ones, which stays invisible
        during the prefill (each layer reads right after writing its own token)
        but corrupts every incremental step afterwards.
        """
        B, T, _ = x.shape
        c = cos[pos:pos + T].unsqueeze(0).unsqueeze(0)     # [1,1,T,D/2]
        s = sin[pos:pos + T].unsqueeze(0).unsqueeze(0)

        def rot(t):
            t1, t2 = t.chunk(2, dim=-1)
            return torch.cat((t1 * c - t2 * s, t1 * s + t2 * c), dim=-1)

        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = rot(q)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        k = rot(k)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        kcache[:, :, pos:pos + T] = k
        vcache[:, :, pos:pos + T] = v
        rep = self.n_head // self.n_kv_head
        kk = kcache[:, :, :pos + T].repeat_interleave(rep, dim=1)
        vv = vcache[:, :, :pos + T].repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, kk, vv, is_causal=(T > 1), dropout_p=0.0)
        y = y.transpose(1, 2).reshape(B, T, self.n_head * self.head_dim)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.hidden, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.hidden, bias=False)
        self.down_proj = nn.Linear(cfg.hidden, cfg.dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x

    def forward_cached(self, x, cos, sin, kcache, vcache, pos):
        x = x + self.attn.forward_cached(self.norm1(x), cos, sin, kcache, vcache, pos)
        x = x + self.mlp(self.norm2(x))
        return x


class Llama(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.dim)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.head = nn.Linear(cfg.dim, cfg.vocab, bias=False)
        if cfg.tie_emb:
            self.head.weight = self.embed.weight
        _cos, _sin = build_rope(cfg.seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", _cos, persistent=False)
        self.register_buffer("rope_sin", _sin, persistent=False)
        self.apply(self._init)
        # scale residual output projections (GPT-2 style init stability)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * cfg.n_layer) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_emb: bool = False):
        n = sum(p.numel() for p in self.parameters())
        if non_emb:
            n -= self.embed.weight.numel()
        return n

    def forward(self, idx, targets=None, loss_chunk=256, weights=None):
        B, T = idx.shape
        x = self.embed(idx)
        cos, sin = self.rope_cos, self.rope_sin
        if getattr(self, "grad_ckpt", False) and self.training:
            from torch.utils.checkpoint import checkpoint
            for blk in self.blocks:
                x = checkpoint(blk, x, cos, sin, use_reentrant=False)
        else:
            for blk in self.blocks:
                x = blk(x, cos, sin)
        x = self.norm(x)
        if targets is None:
            return self.head(x)
        # chunked cross entropy: never materialize [B,T,vocab]
        loss_sum = 0.0
        n_tok = 0
        flat_x = x.reshape(-1, x.size(-1))
        flat_t = targets.reshape(-1)
        flat_w = weights.reshape(-1) if weights is not None else None
        for i in range(0, flat_t.numel(), loss_chunk):
            xs = flat_x[i:i + loss_chunk]
            ts = flat_t[i:i + loss_chunk]
            logits = self.head(xs).float()
            if flat_w is None:
                loss_sum = loss_sum + F.cross_entropy(logits, ts, reduction="sum")
                n_tok += ts.numel()
            else:
                # SFT: only count the tokens whose weight is 1 (assistant turns)
                w = flat_w[i:i + loss_chunk]
                ce = F.cross_entropy(logits, ts, reduction="none")
                loss_sum = loss_sum + (ce * w).sum()
                n_tok += float(w.sum())
        return loss_sum / max(n_tok, 1.0)

    @torch.no_grad()
    def generate(self, idx, max_new=64, temp=1.0, top_k=None, eos_id=None):
        self.eval()
        B, T = idx.shape
        maxT = T + max_new
        _dt = self.embed.weight.dtype
        # one (k, v) pair of buffers PER BLOCK: a shared buffer lets every layer
        # overwrite the others' history (prefill still looks fine, decode breaks).
        cache = [
            (
                torch.zeros(B, self.cfg.n_kv_head, maxT, self.cfg.head_dim, device=idx.device, dtype=_dt),
                torch.zeros(B, self.cfg.n_kv_head, maxT, self.cfg.head_dim, device=idx.device, dtype=_dt),
            )
            for _ in self.blocks
        ]
        # prefill
        x = self.embed(idx)
        for blk, (kc, vc) in zip(self.blocks, cache):
            x = blk.forward_cached(x, self.rope_cos, self.rope_sin, kc, vc, 0)
        x = self.norm(x[:, -1:])
        logits = self.head(x)[:, -1] / temp
        pos = T
        out = idx
        for _ in range(max_new):
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            out = torch.cat([out, nxt], dim=1)
            if eos_id is not None and int(nxt[0, 0]) == eos_id:
                break
            if pos >= maxT - 1:
                break
            x = self.embed(nxt)
            for blk, (kc, vc) in zip(self.blocks, cache):
                x = blk.forward_cached(x, self.rope_cos, self.rope_sin, kc, vc, pos)
            x = self.norm(x)
            logits = self.head(x)[:, -1] / temp
            pos += 1
        self.train()
        return out


DEFAULT_CFG = Config()

if __name__ == "__main__":
    cfg = Config()
    m = Llama(cfg)
    print("params total    :", f"{m.num_params():,}")
    print("params non-emb  :", f"{m.num_params(non_emb=True):,}")
    for n_, p in m.named_parameters():
        pass
    # per-module breakdown
    emb = m.embed.weight.numel()
    print("embed           :", f"{emb:,}")
    print("layers          :", f"{m.num_params() - emb:,}")
    x = torch.randint(0, cfg.vocab, (2, 64))
    loss = m(x, x)
    print("smoke loss      :", float(loss))
    loss.backward()
    print("smoke backward  : ok")
    g = m.generate(torch.randint(0, cfg.vocab, (1, 4)), max_new=8)
    print("smoke generate  :", g.shape)
