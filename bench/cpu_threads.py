"""CPU 线程数 / dtype 调参：84M 小模型的 prefill 与 decode 最佳线程数并不相同。"""
import os
import statistics as st
import sys
import time

import torch

BASE = r"F:\1231\gpt2-beater"
sys.path.insert(0, os.path.join(BASE, "train"))
from model import Config, Llama  # noqa: E402

ck = torch.load(os.path.join(BASE, "out", "model_fp16.pt"), map_location="cpu", weights_only=False)
CFG = Config(**ck["cfg"])
SD = ck["model"]
if "head.weight" not in SD:
    SD = dict(SD); SD["head.weight"] = SD["embed.weight"]

from tokenizers import Tokenizer  # noqa: E402
tok = Tokenizer.from_file(os.path.join(BASE, "data", "tok", "tok.json"))
LONG = torch.tensor([tok.encode(("The history of Rome spans more than a thousand years. " * 60)).ids[:661]],
                    dtype=torch.long)


def build(dtype):
    m = Llama(CFG)
    m.load_state_dict(SD)
    return m.to(dtype).eval()


@torch.no_grad()
def full_forward(m, ids):
    x = m.embed(ids)
    for blk in m.blocks:
        x = blk(x, m.rope_cos, m.rope_sin)
    return m.head(m.norm(x))


@torch.no_grad()
def bench(m, max_new=24, reps=3):
    dt = m.embed.weight.dtype
    B, T = LONG.shape
    maxT = T + max_new
    for _ in range(2):           # warmup: oneDNN/MKL 初始化
        full_forward(m, LONG)

    # --- prefill + 每 token decode（走 KV cache，和真实生成一致）
    tp_list, dec_list = [], []
    for _ in range(reps):
        cache = [(torch.zeros(B, CFG.n_kv_head, maxT, CFG.head_dim, dtype=dt),
                  torch.zeros(B, CFG.n_kv_head, maxT, CFG.head_dim, dtype=dt)) for _ in m.blocks]
        t0 = time.perf_counter()
        x = m.embed(LONG)
        for blk, (kc, vc) in zip(m.blocks, cache):
            x = blk.forward_cached(x, m.rope_cos, m.rope_sin, kc, vc, 0)
        logits = m.head(m.norm(x[:, -1:]))[:, -1]
        tp_list.append(time.perf_counter() - t0)
        steps, pos = [], T
        for _ in range(max_new):
            nxt = logits.argmax(dim=-1, keepdim=True)
            t1 = time.perf_counter()
            x = m.embed(nxt)
            for blk, (kc, vc) in zip(m.blocks, cache):
                x = blk.forward_cached(x, m.rope_cos, m.rope_sin, kc, vc, pos)
            logits = m.head(m.norm(x))[:, -1]
            steps.append(time.perf_counter() - t1)
            pos += 1
        dec_list.append(st.median(steps))

    # --- 一次大 prefill（纯 matmul 受限，无 cache）
    big = []
    for _ in range(reps):
        t2 = time.perf_counter()
        full_forward(m, LONG)
        big.append(time.perf_counter() - t2)

    return st.median(tp_list), st.median(dec_list), st.median(big)


print(f"{'dtype':<9} {'thr':>4} {'prefill 661':>12} {'decode':>10} {'tok/s':>7} {'big fwd 661':>12}")
for dtype in (torch.float32, torch.bfloat16):
    for thr in (4, 8, 12, 16, 24, 32):
        torch.set_num_threads(thr)
        m = build(dtype)
        tp, md, tb = bench(m)
        print(f"{str(dtype).replace('torch.',''):<9} {thr:>4} {tp*1000:>10.0f}ms {md*1000:>8.1f}ms "
              f"{1/md:>7.1f} {tb*1000:>10.0f}ms", flush=True)
        del m
