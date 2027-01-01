"""Extra head-to-head evaluations (beyond BPB/PPL on plain corpora).

Tasks:
  * Multiple-choice zero-shot: piqa, hellaswag, arc_easy, arc_challenge, winogrande
    - score = sum of continuation NLL; acc_raw = pick min sum NLL
    - acc_bpb = pick min (sum NLL / utf-8 bytes of continuation)  [cross-tokenizer fair]
  * lambada: greedy last-word accuracy (batched generation, same code for both models)

Usage:
  python eval/eval_extra.py --which ours --ckpt out/model_fp16.pt --task piqa --json-out data/bench/eval_ours_piqa.json
  python eval/eval_extra.py --which gpt2 --task lambada --json-out data/bench/eval_gpt2_lambada.json
"""
import argparse
import json
import os
import sys
import time

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

BASE = r"F:\1231\gpt2-beater"
BENCH = os.path.join(BASE, "data", "bench")
sys.path.insert(0, os.path.join(BASE, "eval"))
from eval_bpb import GPT2Runner, OursRunner, tok_gpt2, tok_ours  # noqa: E402

MAX_LEN = 1024


# ------------------------------------------------------------------ models
def load_model(which, ckpt):
    if which == "ours":
        tk = tok_ours(os.path.join(BASE, "data", "tok", "tok.json"))
        runner = OursRunner(ckpt, "cuda")
        return tk, runner.model, 0
    tk = tok_gpt2()
    runner = GPT2Runner("cuda")
    return tk, runner.model, 50256


def enc(tk, text):
    return tk.encode(text).ids


# ------------------------------------------------------------------ scoring
@torch.no_grad()
def score_pairs(which, model, tk, pad_id, items, batch=16):
    """items: list of (prefix_text, continuation_text).
    Returns list of (sum_nll, n_choice_tokens, choice_bytes)."""
    out = []
    for st in range(0, len(items), batch):
        chunk = items[st:st + batch]
        seqs, prompts = [], []
        for prefix, cont in chunk:
            p_ids = enc(tk, prefix)
            c_ids = enc(tk, cont)
            if not p_ids:
                p_ids = [pad_id]
            # left-truncate context so total <= MAX_LEN (keep at least 1 target token)
            room = MAX_LEN - len(c_ids)
            if room < 1:
                c_ids = c_ids[:MAX_LEN - 1]
                room = 1
            if len(p_ids) > room:
                p_ids = p_ids[-room:]
            seqs.append(p_ids + c_ids)
            prompts.append(len(p_ids))
        B = len(seqs)
        T = max(len(s) for s in seqs)
        x = torch.full((B, T), pad_id, dtype=torch.long, device="cuda")
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        for i, s in enumerate(seqs):
            p = prompts[i]
            L = len(s)
            lg = logits[i, p - 1:L - 1, :].float()
            tgt = torch.tensor(s[p:], dtype=torch.long, device="cuda")
            nll = F.cross_entropy(lg, tgt, reduction="sum").item()
            out.append((nll, len(s) - p))
    return out


# ------------------------------------------------------------------ multiple choice
def build_mc(task, limit=0):
    if task == "piqa":
        t = pq.read_table(os.path.join(BENCH, "piqa_val.parquet"))
        rows = []
        for i in range(t.num_rows):
            g = t.column("goal")[i].as_py()
            s1 = t.column("sol1")[i].as_py()
            s2 = t.column("sol2")[i].as_py()
            y = int(t.column("label")[i].as_py())
            rows.append((f"Question: {g}\nAnswer:", [" " + s1, " " + s2], y))
    elif task == "hellaswag":
        t = pq.read_table(os.path.join(BENCH, "hellaswag_val.parquet"))
        rows = []
        for i in range(t.num_rows):
            ctx = t.column("ctx")[i].as_py()
            ends = t.column("endings")[i].as_py()
            y = int(t.column("label")[i].as_py())
            rows.append((ctx, [" " + e for e in ends], y))
    elif task in ("arc_easy", "arc_challenge"):
        f = os.path.join(BENCH, task + "_test.parquet")
        t = pq.read_table(f)
        rows = []
        for i in range(t.num_rows):
            q = t.column("question")[i].as_py()
            ch = t.column("choices")[i].as_py()
            ans = t.column("answerKey")[i].as_py()
            texts = [" " + c for c in ch["text"]]
            try:
                y = ch["label"].index(ans)
            except ValueError:
                rows.append(None)
                continue
            rows.append((f"Question: {q}\nAnswer:", texts, y))
        rows = [r for r in rows if r is not None]
    elif task == "winogrande":
        t = pq.read_table(os.path.join(BENCH, "winogrande_val.parquet"))
        rows = []
        for i in range(t.num_rows):
            s = t.column("sentence")[i].as_py()
            o1 = t.column("option1")[i].as_py()
            o2 = t.column("option2")[i].as_py()
            y = int(t.column("answer")[i].as_py()) - 1
            rows.append((" ", [s.replace("_", " " + o1).strip() + "\n",
                               s.replace("_", " " + o2).strip() + "\n"], y))
    else:
        raise ValueError(task)
    if limit:
        rows = rows[:limit]
    return rows


@torch.no_grad()
def run_mc(which, model, tk, pad_id, task, limit=0, batch=16):
    rows = build_mc(task, limit)
    t0 = time.time()
    items, meta = [], []
    for i, (prefix, choices, y) in enumerate(rows):
        for j, c in enumerate(choices):
            items.append((prefix, c))
            meta.append((i, j, len(c.encode("utf-8"))))
    scores = score_pairs(which, model, tk, pad_id, items, batch=batch)
    # aggregate per example
    by_ex = {}
    for (nll, ntok), (i, j, nbytes) in zip(scores, meta):
        by_ex.setdefault(i, []).append((j, nll, ntok, nbytes))
    correct_raw = correct_bpb = 0
    for i, (prefix, choices, y) in enumerate(rows):
        arr = sorted(by_ex[i])
        raw_pick = min(arr, key=lambda a: a[1])[0]
        bpb_pick = min(arr, key=lambda a: a[1] / max(a[3], 1))[0]
        correct_raw += int(raw_pick == y)
        correct_bpb += int(bpb_pick == y)
    n = len(rows)
    res = {"task": task, "which": which, "n": n,
           "acc_raw": correct_raw / n, "acc_bpb": correct_bpb / n,
           "seconds": round(time.time() - t0, 1)}
    print(f"[mc] {task} {which} n={n} acc_raw={res['acc_raw']:.4f} "
          f"acc_bpb={res['acc_bpb']:.4f} ({res['seconds']}s)", flush=True)
    return res


# ------------------------------------------------------------------ lambada
def norm_word(w):
    return w.strip().strip(".,;:!?\"'()[]{}“”‘’").lower()


@torch.no_grad()
def run_lambada(which, model, tk, pad_id, limit=0, batch=16, max_new=8):
    t = pq.read_table(os.path.join(BENCH, "lambada_test.parquet"))
    texts = t.column("text").to_pylist()
    if limit:
        texts = texts[:limit]
    eos_id = 50256 if which == "gpt2" else None
    # build contexts
    exs = []
    for text in texts:
        if " " not in text.strip():
            continue
        ctx_text, target = text.rstrip().rsplit(" ", 1)
        ctx = enc(tk, ctx_text)
        if not ctx:
            ctx = [pad_id]
        ctx = ctx[-(MAX_LEN - 1):]
        exs.append({"ctx": ctx, "gold": target, "seq": list(ctx), "gen": [], "done": False})
    print(f"[lambada] {which} examples={len(exs)}", flush=True)
    t0 = time.time()
    for step in range(max_new):
        active = [e for e in exs if not e["done"]]
        if not active:
            break
        for st in range(0, len(active), batch):
            chunk = active[st:st + batch]
            seqs = [e["seq"] for e in chunk]
            B = len(seqs)
            T = max(len(s) for s in seqs)
            x = torch.full((B, T), pad_id, dtype=torch.long, device="cuda")
            for i, s in enumerate(seqs):
                x[i, :len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            for i, e in enumerate(chunk):
                nxt = int(logits[i, len(e["seq"]) - 1].float().argmax())
                e["seq"].append(nxt)
                e["gen"].append(nxt)
                if eos_id is not None and nxt == eos_id:
                    e["done"] = True
                    continue
                g = tk.decode(e["gen"]).strip()
                if not g:
                    continue
                # stop at first whitespace/newline after the word started
                if any(ch.isspace() for ch in g) or len(g) > 40 or step == max_new - 1:
                    e["done"] = True
        print(f"  step {step+1}: done {sum(1 for e in exs if e['done'])}/{len(exs)} "
              f"({time.time()-t0:.0f}s)", flush=True)
    correct = 0
    for e in exs:
        g = tk.decode(e["gen"]).strip()
        pred = g.split()[0] if g.split() else ""
        if norm_word(pred) == norm_word(e["gold"]):
            correct += 1
    n = len(exs)
    res = {"task": "lambada", "which": which, "n": n,
           "acc": correct / n, "seconds": round(time.time() - t0, 1)}
    print(f"[lambada] {which} n={n} acc={res['acc']:.4f} ({res['seconds']}s)", flush=True)
    return res


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, choices=["ours", "gpt2"])
    ap.add_argument("--ckpt", default=os.path.join(BASE, "out", "model_fp16.pt"))
    ap.add_argument("--task", required=True,
                    choices=["piqa", "hellaswag", "arc_easy", "arc_challenge", "winogrande", "lambada"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    tk, model, pad_id = load_model(args.which, args.ckpt)
    if args.task == "lambada":
        res = run_lambada(args.which, model, tk, pad_id, limit=args.limit, batch=args.batch)
    else:
        res = run_mc(args.which, model, tk, pad_id, args.task, limit=args.limit, batch=args.batch)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
