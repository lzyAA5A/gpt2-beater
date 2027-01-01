"""把 data/gut/*.txt（Project Gutenberg 小说）打成 parquet，供 prep.py tokens 分词。

两种风格各出一份：
  --style natural  : 原文（保留大小写/正常标点）
  --style ptb      : 小写 + PTB 排版（空格分隔标点、clitic 拆分、连字符 @-@）
                     —— LAMBADA 评测文本就是这种风格（5152/5153 行全小写）

用法:
  python tools/gut_to_parquet.py --style natural --out data/fic_natural.parquet --max-mb 900
  python tools/gut_to_parquet.py --style ptb     --out data/fic_ptb.parquet     --max-mb 900
"""
import argparse
import glob
import os
import re

import pyarrow as pa
import pyarrow.parquet as pq

BASE = r"F:\1231\gpt2-beater"
GUT = os.path.join(BASE, "data", "gut")

# 评测集污染保险：1342 = Pride and Prejudice（我们的新域 BPB 评测语料之一）必须排除。
EXCLUDE = {"1342"}


PUNCT = ".,;:!?\"()[]<>%"
CLITIC = re.compile(r"(?<=[A-Za-z])(n't|'s|'re|'ve|'ll|'d|'m)\b")
HYPHEN = re.compile(r"(?<=[A-Za-z])-(?=[A-Za-z])")


def ptbify_lower(text: str) -> str:
    s = text.lower()
    s = HYPHEN.sub(" @-@ ", s)
    s = CLITIC.sub(lambda m: " " + m.group(1), s)
    s = s.replace('"', ' " ').replace("(", " ( ").replace(")", " ) ")
    for c in PUNCT:
        if c in '".()':
            continue
        s = s.replace(c, f" {c} ")
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", choices=["natural", "ptb"], default="natural")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-mb", type=int, default=900)
    ap.add_argument("--min-chars", type=int, default=20000, help="skip tiny books")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(GUT, "*.txt")))
    schema = pa.schema([("text", pa.string())])
    budget = args.max_mb * 1024 * 1024
    tot = 0
    n = 0
    with pq.ParquetWriter(args.out, schema, compression="zstd") as w:
        buf = []
        for p in files:
            if tot >= budget:
                break
            if os.path.splitext(os.path.basename(p))[0] in EXCLUDE:
                continue
            try:
                t = open(p, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            if len(t) < args.min_chars:
                continue
            s = t if args.style == "natural" else ptbify_lower(t)
            buf.append(s)
            tot += len(s.encode())
            n += 1
            if len(buf) >= 128:
                w.write_table(pa.table({"text": buf}, schema=schema))
                buf = []
        if buf:
            w.write_table(pa.table({"text": buf}, schema=schema))
    print(f"[gut] style={args.style} books={n} text={tot/1e6:.1f} MB -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
