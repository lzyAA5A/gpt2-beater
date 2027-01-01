"""Greedy vs sampled generation, to separate a sampling bug from a model problem."""
import os
import sys

import torch

BASE = r"F:\1231\gpt2-beater"
sys.path.insert(0, os.path.join(BASE, "train"))
from model import Config, Llama  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

ck = torch.load(os.path.join(BASE, "out", "model.pt"), map_location="cuda", weights_only=False)
m = Llama(Config(**ck["cfg"])).to("cuda")
m.load_state_dict(ck["model"])
m.eval()
tok = Tokenizer.from_file(os.path.join(BASE, "data", "tok", "tok.json"))

prompt = "The Roman Empire was one of the largest and most influential civilizations in"
ids = torch.tensor([tok.encode(prompt).ids], device="cuda")

with torch.no_grad():
    g = m.generate(ids, max_new=48, temp=1e-6, top_k=1)   # greedy
    print("GREEDY:", tok.decode(g[0].tolist()))
    for t in (0.7, 0.9):
        s = m.generate(ids, max_new=48, temp=t, top_k=50)
        print(f"\nTEMP {t}:", tok.decode(s[0].tolist()))
    # reference: what a plain sliding-window continuation would say (no cache)
    seq = ids.clone()
    for _ in range(24):
        nx = m(seq)[0, -1].argmax().view(1, 1)
        seq = torch.cat([seq, nx], dim=1)
    print("\nNO-CACHE GREEDY:", tok.decode(seq[0].tolist()))
