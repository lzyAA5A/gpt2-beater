"""纯 CPU 实际使用体验测试：加载 / 预填充 / 逐 token 生成 。

用法:
    python bench/cpu_test.py            # 全套
    python bench/cpu_test.py --dtype bf16
不依赖 GPU；直接读 out/model_fp16.pt（fp16 权重 -> fp32/bf16 计算）。
"""
import ctypes
import os
import statistics as st
import sys
import time

import torch
import torch.nn.functional as F

BASE = r"F:\1231\gpt2-beater"
sys.path.insert(0, os.path.join(BASE, "train"))
from model import Config, Llama  # noqa: E402


def rss_mb():
    """进程工作集（Windows）。"""
    try:
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        if not ok:
            return float("nan")
        return c.WorkingSetSize / 1048576
    except Exception:
        return float("nan")


def load(dtype):
    t0 = time.perf_counter()
    ck = torch.load(os.path.join(BASE, "out", "model_fp16.pt"), map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    m = Llama(cfg)
    sd = ck["model"]
    if "head.weight" not in sd:
        sd = dict(sd); sd["head.weight"] = sd["embed.weight"]
    m.load_state_dict(sd)
    m = m.to(dtype).eval()
    return m, cfg, time.perf_counter() - t0


@torch.no_grad()
def decode_timed(m, cfg, ids, max_new, temp, top_k, eos_id):
    """和 Llama.generate 同一套 cache 逻辑，但返回每一步的时间戳。"""
    B, T = ids.shape
    maxT = T + max_new
    dt = m.embed.weight.dtype
    cache = [(torch.zeros(B, cfg.n_kv_head, maxT, cfg.head_dim, dtype=dt),
              torch.zeros(B, cfg.n_kv_head, maxT, cfg.head_dim, dtype=dt)) for _ in m.blocks]
    t_p0 = time.perf_counter()
    x = m.embed(ids)
    for blk, (kc, vc) in zip(m.blocks, cache):
        x = blk.forward_cached(x, m.rope_cos, m.rope_sin, kc, vc, 0)
    x = m.norm(x[:, -1:])
    logits = m.head(x)[:, -1] / temp
    t_prefill = time.perf_counter() - t_p0

    out = ids
    pos = T
    steps = []
    for _ in range(max_new):
        if top_k:
            v, _ = torch.topk(logits, top_k)
            logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        t0 = time.perf_counter()
        out = torch.cat([out, nxt], dim=1)
        if eos_id is not None and int(nxt[0, 0]) == eos_id:
            break
        if pos >= maxT - 1:
            break
        x = m.embed(nxt)
        for blk, (kc, vc) in zip(m.blocks, cache):
            x = blk.forward_cached(x, m.rope_cos, m.rope_sin, kc, vc, pos)
        x = m.norm(x)
        logits = m.head(x)[:, -1] / temp
        steps.append(time.perf_counter() - t0)
        pos += 1
    return out, t_prefill, steps


@torch.no_grad()
def ce_small(m, tok, text, ctx=1024, n_win=6):
    """CPU 上算一小段 ce，确认 fp32 与 GPU bf16 的数值一致。"""
    ids = tok.encode(text).ids[: ctx * n_win + 1]
    x = torch.tensor([ids], dtype=torch.long)
    tot, n = 0.0, 0
    for w in range(n_win):
        a = x[:, w * ctx: (w + 1) * ctx]
        b = x[:, w * ctx + 1: (w + 1) * ctx + 1]
        if a.shape[1] < ctx:
            break
        logits = m(a)
        tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), b.reshape(-1),
                               reduction="sum").item()
        n += b.numel()
    return tot / max(n, 1), n


def main():
    from tokenizers import Tokenizer
    dtype = torch.bfloat16 if "--dtype" in sys.argv and "bf16" in sys.argv else torch.float32
    print(f"torch {torch.__version__} | threads {torch.get_num_threads()} | dtype {dtype}")
    print(f"RSS before load: {rss_mb():.0f} MB")

    m, cfg, t_load = load(dtype)
    print(f"load+cast: {t_load:.1f}s | RSS after load: {rss_mb():.0f} MB")

    tok = Tokenizer.from_file(os.path.join(BASE, "data", "tok", "tok.json"))
    eos = tok.token_to_id("<|endoftext|>")

    # ---- 1) 延迟/吞吐 -------------------------------------------------
    print("\n--- 延迟与吞吐（新生成 64 token）---")
    for prompt in ["The Roman Empire was", "In 1969, the Apollo 11 mission successfully landed"]:
        ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long)
        out, tp, steps = decode_timed(m, cfg, ids, 64, 0.8, 50, eos)
        n = len(steps)
        if n:
            med = st.median(steps) * 1000
            print(f"prompt={len(ids[0]):>3} tok | prefill {tp*1000:7.0f} ms | "
                  f"decode {n} tok, median {med:6.1f} ms/tok = {1000/med:5.1f} tok/s "
                  f"(p90 {sorted(steps)[int(0.9*len(steps))-1]*1000:.0f} ms)")
        print("   ->", tok.decode(out[0].tolist())[:150].replace("\n", " "))

    # 长一点的预填充（模拟「读一段再接着写」）
    long_ctx = ("The history of Rome spans more than a thousand years. " * 60)
    ids = torch.tensor([tok.encode(long_ctx).ids], dtype=torch.long)
    if ids.shape[1] > 1000:
        ids = ids[:, :1000]
    out, tp, steps = decode_timed(m, cfg, ids, 16, 0.8, 50, eos)
    print(f"\n长上下文 prefill: {ids.shape[1]} tok in {tp*1000:.0f} ms "
          f"({ids.shape[1]/tp:.0f} tok/s) | 之后每 token {st.median(steps)*1000:.0f} ms")

    # ---- 2) 数值一致性：CPU fp32 的 ce vs GPU bf16 的 3.2393 -----------
    wt = os.path.join(BASE, "data", "raw", "wikitext103_test.txt")
    text = open(wt, encoding="utf-8", errors="replace").read()
    t0 = time.perf_counter()
    ce, n = ce_small(m, tok, text)
    print(f"\nCPU ce (wikitext 前 {n} token): {ce:.4f} nats ({time.perf_counter()-t0:.1f}s) "
          f"| GPU bf16 全量参考 3.2393")

    # ---- 3) 真实使用：几个 prompt --------------------------------------
    print("\n--- 生成样例（temp 0.8, top_k 50）---")
    for p in ["Photosynthesis is the process by which green plants",
              "A transformer model computes attention by",
              "def fibonacci(n):\n    "]:
        ids = torch.tensor([tok.encode(p).ids], dtype=torch.long)
        out, tp, steps = decode_timed(m, cfg, ids, 80, 0.8, 50, eos)
        print("=" * 70)
        print("PROMPT:", p.replace("\n", "\\n"))
        print("OURS  :", tok.decode(out[0].tolist()))
    print(f"\nRSS end: {rss_mb():.0f} MB")


if __name__ == "__main__":
    main()
