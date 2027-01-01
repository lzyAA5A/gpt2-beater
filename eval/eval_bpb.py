"""Unified BPB / PPL evaluation for our model and for GPT-2 124M.

Protocol (IDENTICAL for both models, only the tokenizer differs):
  * read a plain-text file (one document per line)
  * tokenize the whole text into one stream
  * non-overlapping windows of `ctx` tokens: input = w[:ctx], target = w[1:ctx+1]
  * sum cross-entropy over all predicated tokens
  * BPB = total_nats / (ln2 * bytes_of_original_text)      <- cross-tokenizer fair
  * PPL = exp(total_nats / n_predicted_tokens)             <- per-model-token only

Usage:
  python eval/eval_bpb.py --which ours --ckpt out/model.pt --text data/raw/wikitext103_test.txt --ctx 1024
  python eval/eval_bpb.py --which gpt2 --text data/raw/wikitext103_test.txt --ctx 1024
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


def read_text(path, max_bytes=0):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        t = f.read(max_bytes) if max_bytes else f.read()
    return t


# --------------------------------------------------------------- tokenizers
def tok_ours(model_dir_or_json):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(model_dir_or_json)
    return tok


def tok_gpt2():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gpt2_ref import build_gpt2_tokenizer
    return build_gpt2_tokenizer()


# --------------------------------------------------------------- models
class OursRunner:
    def __init__(self, ckpt, device="cuda"):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
        from model import Config, Llama
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        cfg = Config(**ck["cfg"])
        cfg.seq_len = max(cfg.seq_len, 1)
        m = Llama(cfg).to(device)
        sd = ck["model"]
        if "head.weight" not in sd and "embed.weight" in sd:
            # tied weights: fp16 导出时删掉了重复的 head.weight（省 42 MB）
            sd = dict(sd); sd["head.weight"] = sd["embed.weight"]
        m.load_state_dict(sd)
        m.eval()
        self.model = m
        self.device = device
        self.dtype = torch.bfloat16

    @torch.no_grad()
    def nll_batch(self, x, y):
        with torch.autocast(device_type="cuda", dtype=self.dtype):
            return float(self.model(x, y, loss_chunk=1024)) * y.numel()


class GPT2Runner:
    """Official GPT-2 124M via our own torch forward (eval/gpt2_ref.py)."""

    def __init__(self, device="cuda"):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from gpt2_ref import GPT2Ref
        self.model = GPT2Ref.from_pretrained(device=device, dtype=torch.bfloat16)
        self.device = device

    @torch.no_grad()
    def nll_batch(self, x, y):
        out = self.model(x, y)
        return float(out) * y.numel()


# --------------------------------------------------------------- eval loop
def evaluate(ids, ctx, nll_fn, device, batch=4, label=""):
    N = len(ids)
    n_win = (N - 1) // ctx
    total_nats = 0.0
    n_tok = 0
    t0 = time.time()
    i = 0
    while i < n_win:
        bs = min(batch, n_win - i)
        xs = np.empty((bs, ctx), dtype=np.int64)
        ys = np.empty((bs, ctx), dtype=np.int64)
        for j in range(bs):
            start = (i + j) * ctx
            xs[j] = ids[start:start + ctx]
            ys[j] = ids[start + 1:start + ctx + 1]
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)
        total_nats += nll_fn(x, y)
        n_tok += bs * ctx
        i += bs
        if i % (batch * 20) == 0:
            el = time.time() - t0
            print(f"  [{label}] {i}/{n_win} windows  {n_tok/el/1000:.0f} tok/s", flush=True)
    return total_nats, n_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, choices=["ours", "gpt2"])
    ap.add_argument("--ckpt", default=r"F:\1231\gpt2-beater\out\model.pt")
    ap.add_argument("--tok", default=r"F:\1231\gpt2-beater\data\tok\tok.json")
    ap.add_argument("--text", required=True)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-mb", type=int, default=0)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    text = read_text(args.text, args.max_mb * 1024 * 1024 if args.max_mb else 0)
    n_bytes = len(text.encode("utf-8"))

    if args.which == "ours":
        tk = tok_ours(args.tok)
        ids = np.asarray(tk.encode(text).ids, dtype=np.int64)
        runner = OursRunner(args.ckpt, device)
    else:
        tk = tok_gpt2()
        ids = np.asarray(tk.encode(text).ids, dtype=np.int64)
        runner = GPT2Runner(device)

    n_tok_stream = len(ids)
    print(f"[eval] which={args.which} text={args.text} bytes={n_bytes/1e6:.2f}MB "
          f"tokens={n_tok_stream/1e6:.2f}M ({n_bytes/n_tok_stream:.2f} bytes/tok) ctx={args.ctx}", flush=True)

    total_nats, n_tok = evaluate(ids, args.ctx, runner.nll_batch, device, args.batch,
                                 label=args.which)
    bpb = total_nats / (math.log(2) * n_bytes)
    ppl = math.exp(total_nats / n_tok)
    res = {
        "which": args.which, "text": args.text, "ctx": args.ctx,
        "bytes": n_bytes, "tokens": n_tok,
        "nats": total_nats, "ce_per_token": total_nats / n_tok,
        "ppl": ppl, "bpb": bpb,
    }
    print(f"[eval] RESULT {json.dumps(res, ensure_ascii=False)}", flush=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
