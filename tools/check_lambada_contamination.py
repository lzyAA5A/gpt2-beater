"""自查：LAMBADA 评测句有没有出现在我们新加的小说语料里（污染检查）。

做法：从 LAMBADA test 取 N 句，取每句末尾上下文的 60 字符片段作指纹，
在同一批指纹里逐个在 data/gut/*.txt（抽样若干本）中查找。
命中率高 = 语料被污染，LAMBADA 分数不可信。

用法: python tools/check_lambada_contamination.py [n_needles] [n_books]
"""
import glob
import os
import random
import sys

import pyarrow.parquet as pq

BASE = r"F:\1231\gpt2-beater"
N_NEEDLES = int(sys.argv[1]) if len(sys.argv) > 1 else 100
N_BOOKS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
FP = 60  # 指纹长度（字符）

t = pq.read_table(os.path.join(BASE, "data", "bench", "lambada_test.parquet"))
texts = t.column("text").to_pylist()
random.seed(0)
sample = random.sample(texts, min(N_NEEDLES, len(texts)))
needles = []
for s in sample:
    s = " ".join(s.split())
    if len(s) > FP + 40:
        needles.append(s[-FP - 20:-20])

books = sorted(glob.glob(os.path.join(BASE, "data", "gut", "*.txt")))
random.seed(1)
books = random.sample(books, min(N_BOOKS, len(books)))
blob_parts = []
tot = 0
for p in books:
    try:
        txt = open(p, encoding="utf-8", errors="replace").read()
    except OSError:
        continue
    blob_parts.append(" ".join(txt.split()))
    tot += len(txt)
blob = "\n".join(blob_parts)
print(f"needles={len(needles)} books={len(books)} corpus={tot/1e6:.1f} MB chars")

hits = 0
for n in needles:
    if n in blob:
        hits += 1
print(f"fingerprint hits: {hits}/{len(needles)}  ({hits/max(len(needles),1)*100:.1f}%)")
print("=> 命中 0 表示抽样范围内没有 LAMBADA 原文泄漏" if hits == 0 else "=> 有重叠！")
