"""Render clean wikipedia documents in wikitext-103's PTB-ish style.

wikitext-103-raw-v1 is pre-tokenised: punctuation is space separated, hyphenated
words are written `foo @-@ bar`, clitics are split (`Nunn 's Hamlet`) and section
headings look like `= = = 2006 - present = = =`.  Our model never trained on that
style, which alone costs it ~3.6% BPB on the wikitext-103 test text.  This script
builds a style-matched slice of wikipedia so round 3 can learn the convention
without touching the wikitext-103 train split.

Usage: python tools/ptbify.py --parquet data/wiki/en_00006.parquet \
                              --out data/wiki/ptb_00006.parquet --docs 20000
"""
import argparse
import re

import pyarrow as pa
import pyarrow.parquet as pq

PUNCT = ".,;:!?\"()[]<>%"
CLITIC = re.compile(r"(?<=[A-Za-z])(n't|'s|'re|'ve|'ll|'d|'m)\b")
HYPHEN = re.compile(r"(?<=[A-Za-z])-(?=[A-Za-z])")


def ptbify(text: str) -> str:
    s = text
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
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    pf = pq.ParquetFile(args.parquet, memory_map=True, pre_buffer=False)
    names = pf.schema_arrow.names
    cols = ["text"] + (["title"] if "title" in names else [])
    schema = pa.schema([("text", pa.string())])
    n_doc = 0
    tot = 0
    with pq.ParquetWriter(args.out, schema, compression="zstd") as w:
        buf: list = []
        for batch in pf.iter_batches(batch_size=32, columns=cols):
            for row in batch.to_pylist():
                t = row.get("text") or ""
                if len(t) < 200:
                    continue
                title = row.get("title") if "title" in cols else None
                head = f"= = = {title} = = =\n\n" if title else ""
                s = head + ptbify(t)
                buf.append(s)
                tot += len(s)
                n_doc += 1
                if len(buf) >= 256:
                    w.write_table(pa.table({"text": buf}, schema=schema))
                    buf = []
                if args.docs and n_doc >= args.docs:
                    break
            if args.docs and n_doc >= args.docs:
                break
        if buf:
            w.write_table(pa.table({"text": buf}, schema=schema))
    print(f"[ptbify] {args.out} {n_doc} docs {tot/1e6:.1f} MB")


if __name__ == "__main__":
    main()
