"""val-bin 流 vs 整篇 encode 流：找分叉点（保持原文不变）。"""
import glob
import os

import numpy as np
from tokenizers import Tokenizer

BASE = r"F:\1231\gpt2-beater"
tok = Tokenizer.from_file(os.path.join(BASE, "data", "tok", "tok.json"))
vp = sorted(glob.glob(os.path.join(BASE, "data", "tok", "val_*.bin")))[0]
a = np.asarray(np.memmap(vp, dtype=np.uint16, mode="r")[:200000], dtype=np.int64)

raw = open(os.path.join(BASE, "data", "raw", "heldout_fw_nl.txt"), encoding="utf-8", errors="replace").read()
c = np.asarray(tok.encode(raw[:6 * 1024 * 1024]).ids[:200000], dtype=np.int64)

n = min(len(a), len(c))
diff = np.nonzero(a[:n] != c[:n])[0]
print(f"对比长度 {n}，首个不同位置: {diff[0] if len(diff) else None}，不同数 {len(diff)}")
if len(diff):
    p = int(diff[0])
    print("A 附近:", a[p - 10:p + 10].tolist())
    print("C 附近:", c[p - 10:p + 10].tolist())
    print("A 文本:", repr(tok.decode(a[p - 10:p + 10].tolist())))
    print("C 文本:", repr(tok.decode(c[p - 10:p + 10].tolist())))

