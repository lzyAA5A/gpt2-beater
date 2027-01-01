"""LAMBADA 失败模式量化（ours vs gpt2，同规则）。

分类统计：
  * correct        归一化后命中 gold
  * wrong_word     生成了词但词不对
  * empty/garbage  没生成出词
并统计「句末标点倾向」与平均步数（step 数多 = 分词更碎）。
用法: python tools/lambada_probe.py [n_examples]
"""
import os
import sys
from collections import Counter

import pyarrow.parquet as pq
import torch

BASE = r"F:\1231\gpt2-beater"
sys.path.insert(0, os.path.join(BASE, "eval"))
from eval_bpb import GPT2Runner, OursRunner, tok_gpt2, tok_ours  # noqa: E402
from eval_extra import enc, norm_word  # noqa: E402

MAX_LEN = 1024

# 用法: python tools/lambada_probe.py [n_examples] [--ckpt out/model_fp16.pt] [--only ours]
_ckpt = os.path.join(BASE, "out", "model_fp16.pt")
_only = ""
_args = [a for a in sys.argv[1:]]
N = 400
i = 0
while i < len(_args):
    if _args[i] == "--ckpt":
        _ckpt = _args[i + 1]
        i += 2
    elif _args[i] == "--only":
        _only = _args[i + 1]
        i += 2
    else:
        N = int(_args[i])
        i += 1


@torch.no_grad()
def classify(which, tk, model, pad_id, exs, batch=16, max_new=8):
    stats = Counter()
    steps_hist = Counter()
    for st in range(0, len(exs), batch):
        chunk = exs[st:st + batch]
        seqs = [list(e["ctx"]) for e in chunk]
        gens = [[] for _ in chunk]
        done = [False] * len(chunk)
        nstep = [0] * len(chunk)
        for step in range(max_new):
            act = [i for i in range(len(chunk)) if not done[i]]
            if not act:
                break
            B = len(act)
            T = max(len(seqs[i]) for i in act)
            x = torch.full((B, T), pad_id, dtype=torch.long, device="cuda")
            for j, i in enumerate(act):
                x[j, :len(seqs[i])] = torch.tensor(seqs[i], dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            for j, i in enumerate(act):
                nxt = int(logits[j, len(seqs[i]) - 1].float().argmax())
                seqs[i].append(nxt)
                gens[i].append(nxt)
                nstep[i] += 1
                g = tk.decode(gens[i]).strip()
                if pad_id == 50256 and nxt == 50256:
                    done[i] = True
                elif g and (any(ch.isspace() for ch in g) or len(g) > 40 or step == max_new - 1):
                    done[i] = True
        for i, e in enumerate(chunk):
            g = tk.decode(gens[i]).strip()
            pred = g.split()[0] if g.split() else ""
            if pred.endswith((".", ",", "!", "?", ";", '":')):
                stats["trailing_punct"] += 1
            steps_hist[nstep[i]] += 1
            if not pred:
                stats["empty"] += 1
            elif norm_word(pred) == norm_word(e["gold"]):
                stats["correct"] += 1
            else:
                stats["wrong_word"] += 1
    return stats, steps_hist


def main():
    t = pq.read_table(os.path.join(BASE, "data", "bench", "lambada_test.parquet"))
    texts = t.column("text").to_pylist()[:N]
    tk_o = tok_ours(os.path.join(BASE, "data", "tok", "tok.json"))
    m_o = OursRunner(_ckpt, "cuda").model
    tk_g = tok_gpt2()
    m_g = GPT2Runner("cuda").model
    pairs = []
    if _only != "gpt2":
        pairs.append(("ours", tk_o, m_o, 0))
    if _only != "ours":
        pairs.append(("gpt2", tk_g, m_g, 50256))
    for which, tk, model, pad in pairs:
        exs = []
        for text in texts:
            ctx_text, gold = text.rstrip().rsplit(" ", 1)
            ctx = enc(tk, ctx_text) or [pad]
            exs.append({"ctx": ctx[-(MAX_LEN - 1):], "gold": gold})
        stats, steps = classify(which, tk, model, pad, exs)
        n = len(exs)
        print(f"--- {which} n={n}")
        for k in ("correct", "wrong_word", "empty", "trailing_punct"):
            print(f"    {k:16} {stats[k]:5}  ({stats[k]/n*100:.1f}%)")
        print(f"    acc = {stats['correct']/n*100:.2f}%")
        ks = sorted(steps)
        print(f"    生成步数分布: mean {sum(k*v for k,v in steps.items())/n:.2f} "
              f"min {ks[0]} max {ks[-1]}")


if __name__ == "__main__":
    main()
