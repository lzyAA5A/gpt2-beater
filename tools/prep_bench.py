"""Prepare extra comparison corpora under data/bench/ (text files for eval_bpb.py)."""
import os
import re
import sys

import pyarrow.parquet as pq

BENCH = r"F:\1231\gpt2-beater\data\bench"
RAW = r"F:\1231\gpt2-beater\data\raw"


def dump_wikitext2():
    t = pq.read_table(os.path.join(BENCH, "wikitext2_test.parquet"))
    rows = t.column("text").to_pylist()
    txt = "\n".join("" if r is None else r for r in rows) + "\n"
    out = os.path.join(BENCH, "wikitext2_test.txt")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    print(f"wikitext2_test.txt  {len(txt.encode('utf-8'))/1e6:.2f} MB  {len(txt.split())} words")


def dump_book():
    src = os.path.join(BENCH, "pg1342_raw.txt")
    t = open(src, "r", encoding="utf-8", errors="replace").read()
    m = re.search(r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", t, re.S)
    t = t[m.end():] if m else t
    m = re.search(r"\*\*\* END OF THE PROJECT GUTENBERG EBOOK", t)
    t = t[:m.start()] if m else t
    t = t.strip() + "\n"
    out = os.path.join(BENCH, "book_pride_prejudice.txt")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(t)
    print(f"book_pride_prejudice.txt  {len(t.encode('utf-8'))/1e6:.2f} MB")


def dump_code(limit=1_200_000):
    root = r"F:\1231\linux"
    files = []
    for dirpath, _, names in os.walk(root):
        for n in names:
            if n.endswith(".c"):
                files.append(os.path.join(dirpath, n))
    files.sort()
    parts, total = [], 0
    for p in files:
        try:
            data = open(p, "r", encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        if len(data) < 2000:
            continue
        parts.append(data)
        total += len(data.encode("utf-8", errors="replace"))
        if total >= limit:
            break
    txt = "\n\n".join(parts)
    out = os.path.join(BENCH, "code_kernel.txt")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    print(f"code_kernel.txt  {len(txt.encode('utf-8'))/1e6:.2f} MB  {len(parts)} files")


def main():
    dump_wikitext2()
    dump_book()
    dump_code()


if __name__ == "__main__":
    main()
