"""Check that incremental (KV-cache) decoding matches a plain full forward."""
import os
import sys

import torch
import torch.nn.functional as F

BASE = r"F:\1231\gpt2-beater"
sys.path.insert(0, os.path.join(BASE, "train"))
from model import Config, Llama  # noqa: E402

from tokenizers import Tokenizer  # noqa: E402

ck = torch.load(os.path.join(BASE, "out", "model.pt"), map_location="cuda", weights_only=False)
cfg = Config(**ck["cfg"])
m = Llama(cfg).to("cuda")
m.load_state_dict(ck["model"])
m.eval()
tok = Tokenizer.from_file(os.path.join(BASE, "data", "tok", "tok.json"))

prompt = "The Roman Empire was one of the largest and most influential civilizations in"
ids = torch.tensor([tok.encode(prompt).ids], device="cuda")
T = ids.shape[1]
print("prompt tokens:", T)

with torch.no_grad():
    full = m(ids)                      # [1, T, V] via the training path
    logits_full = full[0, -1]

    # cached prefill
    cache = {
        "k": torch.zeros(1, cfg.n_kv_head, T + 4, cfg.head_dim, device="cuda", dtype=m.embed.weight.dtype),
        "v": torch.zeros(1, cfg.n_kv_head, T + 4, cfg.head_dim, device="cuda", dtype=m.embed.weight.dtype),
    }
    x = m.embed(ids)
    for blk in m.blocks:
        x = blk.forward_cached(x, m.rope_cos, m.rope_sin, cache, 0)
    logits_cached = m.head(m.norm(x[:, -1:]))[:, -1]

    a, b = logits_full, logits_cached
    print("max abs diff:", (a - b).abs().max().item())
    print("top1 full :", int(a.argmax()), repr(tok.decode([int(a.argmax())])))
    print("top1 cached:", int(b.argmax()), repr(tok.decode([int(b.argmax())])))
    top5a = a.topk(5).indices.tolist()
    top5b = b.topk(5).indices.tolist()
    print("top5 full  :", top5a, [tok.decode([i]) for i in top5a])
    print("top5 cached:", top5b, [tok.decode([i]) for i in top5b])

    # one greedy step, both ways
    nxt = a.argmax().view(1, 1)
    seq2 = torch.cat([ids, nxt], dim=1)
    l2_full = m(seq2)[0, -1]
    xx = m.embed(nxt)
    for blk in m.blocks:
        xx = blk.forward_cached(xx, m.rope_cos, m.rope_sin, cache, T)
    l2_cached = m.head(m.norm(xx))[:, -1]
    print("step2 max abs diff:", (l2_full - l2_cached).abs().max().item())
    print("step2 top1 full:", int(l2_full.argmax()), "cached:", int(l2_cached.argmax()))
