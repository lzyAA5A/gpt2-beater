"""对话入口（SFT 后的权重）：按训练时的模板喂 prompt，纯 CPU 即可跑。

模板（训练时用的就是这个）:
    <|endoftext|>User: {q}\\nAssistant: {a}\\n<|endoftext|>User: ...

用法:
    python run_chat.py                       # 交互，多轮
    python run_chat.py --prompt "hello"
    python run_chat.py --ckpt out\\model_chat_fp16.pt --temp 0.7
交互里输入 /reset 清空历史，/exit 退出。

注意：这是 84.6M 参数、只做了 16 分钟 SFT 的小模型。它会「用对话的格式说话」，
但事实性依然不可靠 —— 别拿它当知识库（见 README「质量体检」）。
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
    if "head.weight" not in sd:
        sd = dict(sd); sd["head.weight"] = sd["embed.weight"]
    m.load_state_dict(sd)
    return m.to(dtype).eval(), cfg


@torch.no_grad()
def generate(model, cfg, ids, eos_id, max_new=128, temp=0.7, top_k=40, top_p=0.9,
             rep_penalty=1.15, no_repeat_ngram=4):
    dt = model.embed.weight.dtype
    B, T = ids.shape
    maxT = T + max_new + 1
    cache = [(torch.zeros(B, cfg.n_kv_head, maxT, cfg.head_dim, dtype=dt),
              torch.zeros(B, cfg.n_kv_head, maxT, cfg.head_dim, dtype=dt)) for _ in model.blocks]
    x = model.embed(ids)
    for blk, (kc, vc) in zip(model.blocks, cache):
        x = blk.forward_cached(x, model.rope_cos, model.rope_sin, kc, vc, 0)
    logits = model.head(model.norm(x[:, -1:]))[:, -1] / temp
    pos, new, seen = T, [], set(ids[0].tolist())
    t0 = time.perf_counter()
    for _ in range(max_new):
        lg = logits
        if rep_penalty and rep_penalty != 1.0 and seen:
            idx = torch.tensor(sorted(seen), dtype=torch.long)
            sel = lg[0, idx]
            lg = lg.clone()
            lg[0, idx] = torch.where(sel < 0, sel * rep_penalty, sel / rep_penalty)
        if no_repeat_ngram and no_repeat_ngram > 1:
            hist = ids[0].tolist() + new
            if len(hist) >= no_repeat_ngram:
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
        tid = int(nxt[0, 0])
        if tid == eos_id:
            break
        new.append(tid)
        seen.add(tid)
        yield tid, None
        if pos >= maxT - 1:
            break
        x = model.embed(nxt)
        for blk, (kc, vc) in zip(model.blocks, cache):
            x = blk.forward_cached(x, model.rope_cos, model.rope_sin, kc, vc, pos)
        logits = model.head(model.norm(x))[:, -1] / temp
        pos += 1
    dur = max(time.perf_counter() - t0, 1e-6)
    yield None, {"new": len(new), "tok_s": len(new) / dur}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(BASE, "out", "model_chat_fp16.pt"))
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-penalty", type=float, default=1.15)
    ap.add_argument("--no-repeat-ngram", type=int, default=4)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(BASE, "data", "tok", "tok.json"))
    EOS = tok.token_to_id("<|endoftext|>")
    t0 = time.perf_counter()
    m, cfg = load(a.ckpt, torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    print(f"[load] {os.path.basename(a.ckpt)} -> {a.dtype}, {a.threads} threads, "
          f"{time.perf_counter()-t0:.1f}s | 输入 /reset 清空历史，/exit 退出", file=sys.stderr)

    history = []           # [(role, text)]  -> 拼成 SFT 模板

    def reply(q):
        nonlocal history
        history.append(("user", q))
        prompt = ""
        for role, text in history:
            prompt += f"User: {text}\n" if role == "user" else f"Assistant: {text}\n"
        prompt = prompt.rsplit("Assistant:", 1)[0] + "Assistant:"
        ids = torch.tensor([[EOS] + tok.encode(prompt).ids], dtype=torch.long)
        if ids.shape[1] > cfg.seq_len - a.max_new:          # 历史太长就砍掉最早的一轮
            history = history[1:]
            return reply(q)
        sys.stdout.write("Assistant:")
        sys.stdout.flush()
        stats, text = None, ""
        for tid, st in generate(m, cfg, ids, EOS, max_new=a.max_new, temp=a.temp,
                                top_k=a.top_k, top_p=a.top_p, rep_penalty=a.rep_penalty,
                                no_repeat_ngram=a.no_repeat_ngram):
            if st:
                stats = st
                break
            piece = tok.decode([tid])
            text += piece
            sys.stdout.write(piece)
            sys.stdout.flush()
        history.append(("assistant", text.strip()))
        print()
        if stats:
            print(f"[{stats['new']} tok, {stats['tok_s']:.1f} tok/s]", file=sys.stderr)

    if a.prompt is not None:
        reply(a.prompt)
        return
    while True:
        try:
            q = input("\nUser: ")
        except EOFError:
            break
        if not q.strip():
            continue
        if q.strip() in ("/exit", "/quit"):
            break
        if q.strip() == "/reset":
            history = []
            print("[history cleared]")
            continue
        reply(q.strip())


if __name__ == "__main__":
    main()
