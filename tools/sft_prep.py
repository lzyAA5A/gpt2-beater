"""SFT 语料 -> uint16 token 分片 + 逐 token loss mask（1 = assistant 的话，要学）。

模板（本模型词表只有 <|endoftext|> 一个特殊符号，所以用纯文本角色标记）:
    <|endoftext|> User: {user}\\n Assistant: {assistant}\\n

只对 assistant 的正文和结尾的 <|endoftext|> 记 loss —— 模型要学的是「怎么回答」，
不是「怎么提问」。

用法:
    python tools/sft_prep.py --files "F:\\1231\\chat-llm\\data\\corpus\\smoltalk_*.jsonl" \
        --out data\\sft --max-tokens 120000000
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "train"))

USER_P, ASST_P = "User: ", "Assistant: "

# 这些子语料偏代码/数学，小模型学不动，默认只取一小份
WEAK_PATTERNS = ("apigen", "magicoder", "metamath", "numina")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True, help="glob of messages-format jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=120_000_000)
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    ap.add_argument("--max-conv-tokens", type=int, default=2048)
    ap.add_argument("--weak-frac", type=float, default=0.1,
                    help="代码/数学类子集最多占多少（按 token）")
    ap.add_argument("--tok-json", default=os.path.join(BASE, "data", "tok", "tok.json"))
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok_json)
    EOS = tok.token_to_id("<|endoftext|>")
    os.makedirs(a.out, exist_ok=True)

    def enc(s):
        return tok.encode(s).ids

    files = sorted(glob.glob(a.files))
    if not files:
        raise SystemExit(f"no files for {a.files}")
    weak_budget = int(a.max_tokens * a.weak_frac)
    weak_used = 0
    total = 0
    n_conv = 0
    n_seen = 0

    buf_t = np.empty(a.shard_tokens, dtype=np.uint16)
    buf_m = np.empty(a.shard_tokens, dtype=np.uint8)
    fill = 0
    shard_i = 0
    t0 = time.time()

    def flush(force=False):
        nonlocal fill, shard_i
        if fill == 0 or (fill < a.shard_tokens and not force):
            return
        p = os.path.join(a.out, f"sft_{shard_i:03d}.bin")
        buf_t[:fill].tofile(p)
        buf_m[:fill].tofile(p + ".mask")
        print(f"[sft] wrote {p} ({fill/1e6:.1f}M tok)", flush=True)
        shard_i += 1
        fill = 0

    for path in files:
        is_weak = any(w in os.path.basename(path).lower() for w in WEAK_PATTERNS)
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if total >= a.max_tokens or (is_weak and weak_used >= weak_budget):
                    break
                n_seen += 1
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                msgs = d.get("messages") or d.get("conversations")
                if not isinstance(msgs, list) or len(msgs) < 2:
                    continue
                ids, mask = [], []

                def add(txt, m):
                    t = enc(txt)
                    ids.extend(t)
                    mask.extend([m] * len(t))

                ids.append(EOS); mask.append(0)
                ok = True
                for m in msgs:
                    role = (m.get("role") or m.get("from") or "").lower()
                    content = m.get("content") or m.get("value") or ""
                    if not isinstance(content, str) or not content.strip():
                        ok = False
                        break
                    if role in ("user", "human"):
                        add(USER_P + content.strip() + "\n", 0)
                    elif role in ("assistant", "gpt", "bot"):
                        add(ASST_P + content.strip() + "\n", 1)
                        ids.append(EOS); mask.append(1)      # 学会收尾
                    else:                                     # system 等 -> 当上下文，不学
                        add(content.strip() + "\n", 0)
                    if len(ids) > a.max_conv_tokens:
                        break
                if not ok or len(ids) < 8 or sum(mask) < 8:
                    continue
                n = len(ids)
                if fill + n > a.shard_tokens:
                    flush(force=True)
                if fill + n > a.shard_tokens:                 # 单条就超过一个 shard
                    continue
                buf_t[fill:fill + n] = np.asarray(ids, dtype=np.uint16)
                buf_m[fill:fill + n] = np.asarray(mask, dtype=np.uint8)
                fill += n
                total += n
                n_conv += 1
                if is_weak:
                    weak_used += n
                if n_conv % 20000 == 0:
                    print(f"[sft] {n_conv} convs {total/1e6:.1f}M tok "
                          f"({total/(time.time()-t0)/1e6:.2f}M tok/s)", flush=True)
        print(f"[sft] done {os.path.basename(path)} -> total {total/1e6:.1f}M tok", flush=True)

    flush(force=True)
    print(f"[sft] TOTAL convs={n_conv} tokens={total/1e6:.1f}M shards={shard_i} "
          f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
