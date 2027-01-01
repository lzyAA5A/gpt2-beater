"""Debug LAMBADA greedy predictions for both models on a few examples."""
import os
import sys

import pyarrow.parquet as pq
import torch

BASE = r"F:\1231\gpt2-beater"
sys.path.insert(0, os.path.join(BASE, "eval"))
from eval_bpb import GPT2Runner, OursRunner, tok_gpt2, tok_ours  # noqa: E402
from eval_extra import enc  # noqa: E402


def greedy_dump(tk, model, pad_id, ctx_ids, n=8):
    seq = list(ctx_ids)
    gen = []
    with torch.no_grad():
        for _ in range(n):
            x = torch.tensor([seq], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            nxt = int(logits[0, -1].float().argmax())
            seq.append(nxt)
            gen.append(nxt)
            g = tk.decode(gen).strip()
            if g and (any(ch.isspace() for ch in g) or len(g) > 40):
                break
    return tk.decode(gen).strip()


def main():
    t = pq.read_table(os.path.join(BASE, "data", "bench", "lambada_test.parquet"))
    texts = t.column("text").to_pylist()[:12]
    tk_o = tok_ours(os.path.join(BASE, "data", "tok", "tok.json"))
    m_o = OursRunner(os.path.join(BASE, "out", "model_fp16.pt"), "cuda").model
    tk_g = tok_gpt2()
    m_g = GPT2Runner("cuda").model
    for text in texts:
        ctx_text, gold = text.rstrip().rsplit(" ", 1)
        po = greedy_dump(tk_o, m_o, 0, enc(tk_o, ctx_text)[-1023:])
        pg = greedy_dump(tk_g, m_g, 50256, enc(tk_g, ctx_text)[-1023:])
        print(f"GOLD={gold!r:20} OURS={po.split()[0] if po.split() else po!r:20} GPT2={pg.split()[0] if pg.split() else pg!r:20}")
        print("  ctx:", ctx_text[-80:])


if __name__ == "__main__":
    main()
