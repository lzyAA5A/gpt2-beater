"""纯 CPU 生成（流式）。这是「拿这个模型当本地小助手」的真实入口。

用法:
    python run_cpu.py --prompt "In 1969, the Apollo 11 mission" --max-new 128
    python run_cpu.py --repl                 # 交互，输入一段提示回车即生成
    python run_cpu.py --repl --temp 0.7 --top-k 40 --threads 8

默认 bf16 + 8 线程：短上下文逐 token 生成约 55 tok/s（见 bench/cpu_threads.py）。
想要长输入（上千 token）的快 prefill 就加 --dtype fp32 --threads 24。
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "train"))
from model import Config, Llama  # noqa: E402


def load(ckpt, dtype):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    m = Llama(cfg)
    sd = ck["model"]
    if "head.weight" not in sd:            # tied weights: head 复用 embed
        sd = dict(sd); sd["head.weight"] = sd["embed.weight"]
    m.load_state_dict(sd)
    return m.to(dtype).eval(), cfg


class Gen:
    """KV-cache 增量解码 + 流式吐出 token。"""

    def __init__(self, model, cfg):
        self.m, self.cfg = model, cfg
        self.dt = model.embed.weight.dtype

    @torch.no_grad()
    def stream(self, ids, max_new=128, temp=0.8, top_k=50, top_p=0.9, eos_id=None,
               rep_penalty=1.0, no_repeat_ngram=0):
        m, cfg = self.m, self.cfg
        B, T = ids.shape
        maxT = T + max_new + 1
        cache = [(torch.zeros(B, cfg.n_kv_head, maxT, cfg.head_dim, dtype=self.dt),
                  torch.zeros(B, cfg.n_kv_head, maxT, cfg.head_dim, dtype=self.dt)) for _ in m.blocks]

        t0 = time.perf_counter()
        x = m.embed(ids)
        for blk, (kc, vc) in zip(m.blocks, cache):
            x = blk.forward_cached(x, m.rope_cos, m.rope_sin, kc, vc, 0)
        logits = m.head(m.norm(x[:, -1:]))[:, -1] / temp
        prefill = time.perf_counter() - t0

        pos, n = T, 0
        new_ids = []
        seen = set(ids[0].tolist())          # 已出现过的 token（含 prompt）
        t_first = None
        for _ in range(max_new):
            lg = logits
            # repetition penalty: 出现过的 token 降权（>1.0 生效）
            if rep_penalty and rep_penalty != 1.0 and seen:
                idx = torch.tensor(sorted(seen), dtype=torch.long)
                sel = lg[0, idx]
                lg = lg.clone()
                lg[0, idx] = torch.where(sel < 0, sel * rep_penalty, sel / rep_penalty)
            # no-repeat n-gram: 禁止让最近 n-1 个 token 再次凑成出现过的 n-gram
            if no_repeat_ngram and no_repeat_ngram > 1 and len(new_ids) + T >= no_repeat_ngram:
                hist = ids[0].tolist() + new_ids
                prefix = tuple(hist[-(no_repeat_ngram - 1):])
                banned = {hist[i + no_repeat_ngram - 1]
                          for i in range(len(hist) - no_repeat_ngram + 1)
                          if tuple(hist[i:i + no_repeat_ngram - 1]) == prefix}
                if banned:
                    lg = lg.clone()
                    lg[0, torch.tensor(sorted(banned), dtype=torch.long)] = float("-inf")
            if top_k:
                v, _ = torch.topk(lg, min(top_k, lg.shape[-1]))
                lg = lg.masked_fill(lg < v[:, [-1]], float("-inf"))
            probs = F.softmax(lg, dim=-1)
            if top_p and top_p < 1.0:
                sp, si = torch.sort(probs, descending=True)
                cum = torch.cumsum(sp, dim=-1)
                keep = cum - sp < top_p
                mask = torch.zeros_like(probs, dtype=torch.bool)
                mask.scatter_(-1, si, keep)
                probs = probs * mask
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            nxt = torch.multinomial(probs, 1)
            if t_first is None:
                t_first = time.perf_counter()
            new_ids.append(int(nxt[0, 0]))
            seen.add(new_ids[-1])
            yield new_ids[-1], None            # 先吐 token（可即时打印）
            if eos_id is not None and int(nxt[0, 0]) == eos_id:
                break
            n += 1
            if pos >= maxT - 1 or n >= max_new:
                break
            x = m.embed(nxt)
            for blk, (kc, vc) in zip(m.blocks, cache):
                x = blk.forward_cached(x, m.rope_cos, m.rope_sin, kc, vc, pos)
            logits = m.head(m.norm(x))[:, -1] / temp
            pos += 1
        dur = max(time.perf_counter() - (t_first or t0), 1e-6)
        yield None, {"new": n, "prefill_ms": prefill * 1000, "tok_s": n / dur}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(BASE, "out", "model_fp16.pt"))
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--repl", action="store_true")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--greedy", action="store_true", help="temp->0, 不采样")
    ap.add_argument("--rep-penalty", type=float, default=1.15,
                    help="已出现 token 的降权系数（1.0 关闭）")
    ap.add_argument("--no-repeat-ngram", type=int, default=4,
                    help="禁止重复的 n-gram 长度（0 关闭）")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(BASE, "data", "tok", "tok.json"))
    eos = tok.token_to_id("<|endoftext|>")

    t0 = time.perf_counter()
    m, cfg = load(a.ckpt, dtype)
    print(f"[load] {os.path.basename(a.ckpt)} -> {a.dtype}, "
          f"{a.threads} threads, {time.perf_counter()-t0:.1f}s", file=sys.stderr)
    g = Gen(m, cfg)

    def run(prompt):
        ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long)
        sys.stdout.write(prompt)
        sys.stdout.flush()
        stats = None
        for tid, st in g.stream(ids, max_new=a.max_new,
                                temp=(1e-6 if a.greedy else a.temp),
                                top_k=(None if a.greedy else a.top_k),
                                top_p=a.top_p, eos_id=eos,
                                rep_penalty=a.rep_penalty,
                                no_repeat_ngram=a.no_repeat_ngram):
            if st:
                stats = st
                continue
            sys.stdout.write(tok.decode([tid]))
            sys.stdout.flush()
        print()
        if stats:
            print(f"[{stats['new']} tok, prefill {stats['prefill_ms']:.0f} ms, "
                  f"{stats['tok_s']:.1f} tok/s]", file=sys.stderr)

    if a.prompt is not None:
        run(a.prompt)
        return
    print("输入提示后回车即生成（空行退出）。", file=sys.stderr)
    while True:
        try:
            p = input(">>> ")
        except EOFError:
            break
        if not p.strip():
            break
        run(p)
        print("-" * 70)


if __name__ == "__main__":
    main()
