"""按 SFT 模板跑几个对话 prompt，看模型是否学会「回答」而不是「续写」。

模板: <|endoftext|> User: {q}\\nAssistant: {a}\\n<|endoftext|>
用法: python tools/chat_test.py --ckpt out_chat/model_fp16.pt
"""
import argparse
import os
import sys
import time

import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "train"))
from model import Config, Llama  # noqa: E402

PROMPTS = ["hello", "Introduce yourself", "What can you do?",
           "What is the capital of France?", "Explain photosynthesis in one sentence."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(BASE, "out_sft_pilot", "model.pt"))
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(BASE, "data", "tok", "tok.json"))
    EOS = tok.token_to_id("<|endoftext|>")

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    m = Llama(cfg)
    sd = ck["model"]
    if "head.weight" not in sd:
        sd = dict(sd); sd["head.weight"] = sd["embed.weight"]
    m.load_state_dict(sd)
    m = m.to(torch.bfloat16).eval()

    for q in PROMPTS:
        prompt = f"User: {q}\nAssistant:"
        ids = [EOS] + tok.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = m.generate(x, max_new=a.max_new, temp=a.temp, top_k=40, eos_id=EOS)
        txt = tok.decode(out[0].tolist()[len(ids):])
        print("=" * 72)
        print("USER:", q)
        print("ASST:", txt if txt.strip() else "(空)")
        print(f"[{time.perf_counter()-t0:.1f}s]")


if __name__ == "__main__":
    main()
