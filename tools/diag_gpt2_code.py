"""诊断：GPT-2 在 kernel C 上为什么惨到 3.49 BPB？
先查分词器（我自建的 GPT-2 BPE 是否在 tab / 符号上坏了），再看逐窗口。
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

BASE = r"F:\1231\gpt2-beater"
sys.path.insert(0, os.path.join(BASE, "eval"))
from eval_bpb import tok_gpt2, tok_ours, GPT2Runner, OursRunner  # noqa: E402

TXT = os.path.join(BASE, "data", "bench", "code_kernel.txt")
text = open(TXT, encoding="utf-8", errors="replace").read()
snippet = text[:20000]

for name, tk in (("gpt2", tok_gpt2()), ("ours", tok_ours(os.path.join(BASE, "data", "tok", "tok.json")))):
    ids = tk.encode(snippet).ids
    back = tk.decode(ids)
    print(f"--- {name}: chars {len(snippet)} tokens {len(ids)} "
          f"bytes/tok {len(snippet.encode())/len(ids):.2f} "
          f"roundtrip_ok={back == snippet}")

tg = tok_gpt2()
for s in ["\t", "\t\t", "\tint x = 0;\n", "}\n", "#include <linux/sched.h>\n",
          "static inline u64 calc_delta_fair(u64 delta, struct sched_entity *se)\n"]:
    ids = tg.encode(s).ids
    print(f"gpt2 {s!r:70} -> {len(ids)} tok  {ids[:12]}")

# 逐窗口 BPB（同样协议，ctx 1024）
sys.path.insert(0, os.path.join(BASE, "eval"))


def per_window(which, ctx=1024, n_win=40):
    if which == "gpt2":
        tk, m = tg, GPT2Runner("cuda")
    else:
        tk, m = tok_ours(os.path.join(BASE, "data", "tok", "tok.json")), OursRunner(
            os.path.join(BASE, "out", "model_fp16.pt"), "cuda")
    ids = tk.encode(text).ids
    model = m.model
    out = []
    with torch.no_grad():
        for w in range(n_win):
            a = ids[w * ctx:(w + 1) * ctx]
            b = ids[w * ctx + 1:(w + 1) * ctx + 1]
            if len(b) < ctx:
                break
            x = torch.tensor([a], device="cuda")
            y = torch.tensor([b], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                  y.reshape(-1), reduction="sum").item()
            # 该窗口对应的字节数 = decode 出来的文本字节数
            wtxt = tk.decode(b)
            nbytes = len(wtxt.encode())
            out.append((w, nll, ntons := len(b), nbytes, nll / max(nbytes, 1) / np.log(2)))
    return out


for which in ("gpt2", "ours"):
    rows = per_window(which)
    bpb = np.array([r[4] for r in rows])
    print(f"\n{which}: windows {len(rows)} mean BPB {bpb.mean():.3f} "
          f"median {np.median(bpb):.3f} min {bpb.min():.3f} max {bpb.max():.3f}")
    worst = sorted(rows, key=lambda r: -r[4])[:3]
    for w, nll, nt, nb, b in worst:
        print(f"   worst win#{w}: bpb {b:.2f} nll {nll:.0f} tok {nt} bytes {nb} "
              f"(bytes/tok {nb/nt:.2f})")
