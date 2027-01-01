"""找出 val-bin 流与 prep-way 重编码流的分叉点。"""
import glob
import os

import numpy as np

BASE = r"F:\1231\gpt2-beater"
from tokenizers import Tokenizer

tok = Tokenizer.from_file(os.path.join(BASE, "data", "tok", "tok.json"))
eos = tok.token_to_id("<|endoftext|>")
vp = sorted(glob.glob(os.path.join(BASE, "data", "tok", "val_*.bin")))[0]
a = np.asarray(np.memmap(vp, dtype=np.uint16, mode="r")[:200000], dtype=np.int64)

raw = open(os.path.join(BASE, "data", "raw", "heldout_fw.txt"), encoding="utf-8", errors="replace").read()
ids, buf = [], []
for line in raw.split("\n"):
    if not line.strip():
        continue
    buf.append(line)
    if len(buf) >= 256:
        for e in tok.encode_batch(buf):
            ids.extend(e.ids)
            ids.append(eos)
        buf = []
b = np.asarray(ids[:200000], dtype=np.int64)

n = min(len(a), len(b))
diff = np.nonzero(a[:n] != b[:n])[0]
print("比对长度", n, " 首个不同位置:", diff[0] if len(diff) else None, " 不同 token 数:", len(diff))
if len(diff):
    p = int(diff[0])
    print("A[p-20:p+20]:", tok.decode(a[p - 20:p + 20].tolist())[-260:])
    print("  A ids:", a[p - 8:p + 8].tolist())
    print("B[p-20:p+20]:", tok.decode(b[p - 20:p + 20].tolist())[-260:])
    print("  B ids:", b[p - 8:p + 8].tolist())
print("A 前 40 与前 20 docs 一致？", np.array_equal(a[:2000], b[:2000]))
