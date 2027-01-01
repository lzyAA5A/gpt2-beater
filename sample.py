"""Sample from our model (and optionally GPT-2) on a few prompts."""
import os
import sys

import torch

BASE = r"F:\1231\gpt2-beater"
sys.path.insert(0, os.path.join(BASE, "train"))
from model import Config, Llama  # noqa: E402

PROMPTS = [
    "The Roman Empire was one of the largest and most influential civilizations in",
    "Photosynthesis is the process by which green plants",
    "def fibonacci(n):\n    ",
    "In 1969, the Apollo 11 mission successfully landed",
]


def load(ckpt, device="cuda"):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = Config(**ck["cfg"])
    m = Llama(cfg).to(device)
    sd = ck["model"]
    if "head.weight" not in sd and "embed.weight" in sd:
        # tied weights: fp16 导出时删掉了重复的 head.weight（省 42 MB）
        sd = dict(sd); sd["head.weight"] = sd["embed.weight"]
    m.load_state_dict(sd)
    m.eval()
    return m


def main():
    from tokenizers import Tokenizer
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--ckpt" in sys.argv:
        args = [sys.argv[sys.argv.index("--ckpt") + 1]]
    ckpt = args[0] if args else os.path.join(BASE, "out", "model.pt")
    tok = Tokenizer.from_file(os.path.join(BASE, "data", "tok", "tok.json"))
    m = load(ckpt)
    eos = tok.token_to_id("<|endoftext|>")
    for p in PROMPTS:
        ids = torch.tensor([tok.encode(p).ids], device="cuda")
        with torch.no_grad():
            out = m.generate(ids, max_new=80, temp=0.8, top_k=50, eos_id=eos)
        print("=" * 70)
        print("PROMPT:", p)
        print("OURS  :", tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
