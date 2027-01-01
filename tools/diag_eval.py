"""诊断：为什么训练期 val_loss（3.13）与 eval_bpb 的 ours（3.39 / 3.76）差 0.26。

对照三条通路（同一个模型 out/model.pt）：
  A. val_*.bin 前 N 个窗口（训练期 evaluate() 的取法，固定窗口）
  B. heldout_fw.txt 按 prep.py 的方式编码（逐文档 + eos），前 N 个窗口
  C. heldout_fw.txt 按 eval_bpb.py 的方式编码（整篇一次 encode），前 N 个窗口

另外打印：val bin 前若干 token 解码出来是什么文本，以及三种流的 bytes/token。
"""
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

BASE = r"F:\1231\gpt2-beater"
sys.path.insert(0, os.path.join(BASE, "train"))
from model import Config, Llama  # noqa: E402

CTX = 1024
NB = 8          # 与训练期 --eval-batches 8 一致
MB = 4          # micro_batch 4
NTOK = NB * MB * CTX


def load_model(ckpt=os.path.join(BASE, "out", "model.pt")):
    ck = torch.load(ckpt, map_location="cuda", weights_only=False)
    m = Llama(Config(**ck["cfg"])).cuda()
    m.load_state_dict(ck["model"])
    m.eval()
    return m


@torch.no_grad()
def loss_of_stream(m, ids, chunk_loss=2048):
    """固定窗口 NB*MB 个，与 train.py evaluate() 同构。"""
    losses = []
    for b in range(NB):
        base = b * MB * CTX
        x = np.stack([ids[base + i * CTX: base + i * CTX + CTX] for i in range(MB)]).astype(np.int64)
        y = np.stack([ids[base + i * CTX + 1: base + i * CTX + CTX + 1] for i in range(MB)]).astype(np.int64)
        x = torch.from_numpy(x).cuda()
        y = torch.from_numpy(y).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses.append(float(m(x, y, loss_chunk=chunk_loss)))
    return float(np.mean(losses))


def main():
    from tokenizers import Tokenizer
    m = load_model()
    tok = Tokenizer.from_file(os.path.join(BASE, "data", "tok", "tok.json"))
    eos = tok.token_to_id("<|endoftext|>")

    # ---- A: val bin
    vp = sorted(glob.glob(os.path.join(BASE, "data", "tok", "val_*.bin")))
    print("val shards:", [os.path.basename(p) for p in vp])
    a = np.memmap(vp[0], dtype=np.uint16, mode="r")
    print(f"val bin tokens total: {len(a)/1e6:.1f}M")
    idsA = np.asarray(a[:NTOK + CTX], dtype=np.int64)
    print("A val-bin  decode[0:80]:", repr(tok.decode(idsA[:80].tolist())[:220]))
    print(f"A val-bin  loss(first {NTOK} tok) = {loss_of_stream(m, idsA):.4f}")

    # ---- 文本
    raw = open(os.path.join(BASE, "data", "raw", "heldout_fw.txt"), encoding="utf-8", errors="replace").read()
    print(f"heldout bytes={len(raw.encode())/1e6:.2f}MB docs={raw.count(chr(10))+1}")

    # ---- B: prep.py 方式（逐文档 + eos）
    docs, buf = [], []
    for line in raw.split("\n"):
        s = line.replace("\r\n", "\n")
        if not s.strip():
            continue
        buf.append(s)
        if len(buf) >= 256:
            for e in tok.encode_batch(buf):
                docs.extend(e.ids)
                docs.append(eos)
            buf = []
    if buf:
        for e in tok.encode_batch(buf):
            docs.extend(e.ids)
            docs.append(eos)
    idsB = np.asarray(docs[:NTOK + CTX], dtype=np.int64)
    print("B prep-way decode[0:80]:", repr(tok.decode(idsB[:80].tolist())[:220]))
    print(f"B prep-way loss(first {NTOK} tok) = {loss_of_stream(m, idsB):.4f}")

    # ---- C: eval_bpb 方式（整篇一次 encode）
    idsC = np.asarray(tok.encode(raw[:4 * 1024 * 1024]).ids[:NTOK + CTX], dtype=np.int64)
    print("C whole-encode decode[0:80]:", repr(tok.decode(idsC[:80].tolist())[:220]))
    print(f"C whole-encode loss(first {NTOK} tok) = {loss_of_stream(m, idsC):.4f}")

    print("\nbytes/token: A(bin)=%.3f" % (len(raw.encode()) / max(1, len(idsA))))
    print("bos/eos ids:", tok.token_to_id("<|endoftext|>"), "vocab:", tok.get_vocab_size())


if __name__ == "__main__":
    main()
