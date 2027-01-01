"""Turn parquet text into (a) a tokenizer training sample, (b) uint16 token shards.

Sub-commands:
  sample   --parquet <f.parquet> --out <tok_sample.txt> [--mb 200]
  raw      --parquet <f.parquet> --out <file.txt> [--mb 20] [--skip-mb 0]
  tokens   --parquet <f.parquet>[,...] --tok <tok.json> --out <prefix> [--workers 4]

Token stream format: documents joined by <|endoftext|>. Written as raw uint16.
"""
import argparse
import io
import json
import os
import sys
import time

import pyarrow.parquet as pq

EOS = "<|endoftext|>"


def iter_texts(path, skip_rows=0, batch_size=64):
    pf = pq.ParquetFile(path, memory_map=True, pre_buffer=False)
    col = "text" if "text" in pf.schema_arrow.names else pf.schema_arrow.names[0]
    seen = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=[col]):
        vals = batch.column(0).to_pylist()
        for v in vals:
            if seen < skip_rows:
                seen += 1
                continue
            if v:
                yield v


def cmd_sample(args):
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    target = args.mb * 1024 * 1024
    written = 0
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for t in iter_texts(args.parquet):
            s = t.replace("\r\n", "\n").strip()
            if not s:
                continue
            f.write(s.replace("\n", " ") + "\n")
            written += len(s.encode("utf-8"))
            if written >= target:
                break
    print(f"[sample] {args.out} {written/1e6:.1f} MB in {time.time()-t0:.1f}s "
          f"({written/1e6/(time.time()-t0):.1f} MB/s)", flush=True)


def cmd_raw(args):
    """Write plain text for eval.

    Default: newlines inside a document are flattened to spaces (legacy).
    --keep-newlines: keep them, so the eval stream matches the training
    stream (cmd_tokens only normalises CRLF). Documents are separated by a
    single newline either way.
    """
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    target = args.mb * 1024 * 1024
    skip_rows = args.skip_rows
    written = 0
    n_doc = 0
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for t in iter_texts(args.parquet, skip_rows=skip_rows):
            if getattr(args, "keep_newlines", False):
                s = t.replace("\r\n", "\n").strip()
            else:
                s = " ".join(t.replace("\r\n", "\n").split("\n")).strip()
            if len(s) < 200:
                continue
            f.write(s + "\n")
            written += len(s.encode("utf-8"))
            n_doc += 1
            if written >= target:
                break
    print(f"[raw] {args.out} {written/1e6:.1f} MB, {n_doc} docs", flush=True)


def cmd_tokens(args):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tok)
    eos = tok.token_to_id(EOS)
    voc = tok.get_vocab_size()
    assert voc <= 65535, "uint16 shards need vocab <= 65535"

    parquets = args.parquet.split(",")
    os.makedirs(args.out, exist_ok=True)
    total = 0
    for pi, path in enumerate(parquets):
        name = os.path.splitext(os.path.basename(path))[0]
        out_bin = os.path.join(args.out, f"{args.prefix}_{name}.bin")
        if os.path.exists(out_bin) and os.path.getsize(out_bin) > 1024:
            print(f"[tokens] skip {out_bin} (exists)", flush=True)
            total += os.path.getsize(out_bin) // 2
            continue
        import numpy as np

        t0 = time.time()
        n_tok = 0
        n_doc = 0
        tmp = out_bin + ".part"
        with open(tmp, "wb") as f:
            docs = []
            for t in iter_texts(path):
                s = t.replace("\r\n", "\n")
                if not s.strip():
                    continue
                docs.append(s)
                if len(docs) >= args.chunk_docs:
                    encs = tok.encode_batch(docs)
                    parts = []
                    for e in encs:
                        parts.append(np.asarray(e.ids, dtype=np.uint16))
                        parts.append(np.asarray([eos], dtype=np.uint16))
                        n_tok += len(e.ids) + 1
                    f.write(np.concatenate(parts).tobytes())
                    n_doc += len(docs)
                    docs = []
                    if n_doc % (args.chunk_docs * 20) == 0:
                        el = time.time() - t0
                        print(f"[tokens] {name} docs={n_doc} tok={n_tok/1e6:.1f}M "
                              f"{n_tok/el/1000:.0f}k tok/s", flush=True)
            if docs:
                encs = tok.encode_batch(docs)
                parts = []
                for e in encs:
                    parts.append(np.asarray(e.ids, dtype=np.uint16))
                    parts.append(np.asarray([eos], dtype=np.uint16))
                    n_tok += len(e.ids) + 1
                f.write(np.concatenate(parts).tobytes())
                n_doc += len(docs)
        os.replace(tmp, out_bin)
        total += n_tok
        print(f"[tokens] DONE {name}: {n_doc} docs, {n_tok/1e6:.1f}M tok, "
              f"{n_tok/(time.time()-t0)/1000:.0f} tok/s -> {out_bin}", flush=True)
    print(f"[tokens] total {total/1e9:.3f}B tokens", flush=True)


def cmd_wiki(args):
    """WikiText-103 raw parquet -> plain text file (one row per line, rows that are
    headers/empty are kept as in the original dataset)."""
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pf = pq.ParquetFile(args.parquet)
    rows = []
    for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
        rows.extend(batch.column(0).to_pylist())
    txt = "\n".join(r if r is not None else "" for r in rows)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    print(f"[wiki] {args.out} rows={len(rows)} bytes={len(txt.encode('utf-8'))/1e6:.2f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample"); p.add_argument("--parquet", required=True); p.add_argument("--out", required=True); p.add_argument("--mb", type=int, default=200)
    p = sub.add_parser("raw"); p.add_argument("--parquet", required=True); p.add_argument("--out", required=True); p.add_argument("--mb", type=int, default=20); p.add_argument("--skip-rows", type=int, default=0); p.add_argument("--keep-newlines", action="store_true")
    p = sub.add_parser("tokens"); p.add_argument("--parquet", required=True); p.add_argument("--tok", required=True); p.add_argument("--out", required=True); p.add_argument("--prefix", default="fw"); p.add_argument("--chunk-docs", type=int, default=256); p.add_argument("--batch-docs", type=int, default=256)
    p = sub.add_parser("wiki"); p.add_argument("--parquet", required=True); p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"sample": cmd_sample, "raw": cmd_raw, "tokens": cmd_tokens, "wiki": cmd_wiki}[args.cmd](args)


if __name__ == "__main__":
    main()
