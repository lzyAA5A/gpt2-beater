"""Run the full head-to-head comparison and print the result table.

ours: BPB/PPL on wikitext-103 test and held-out fineweb text (non-overlapping
      windows of `ctx` tokens, identical protocol to the GPT-2 numbers).
"""
import json
import os
import subprocess
import sys

BASE = r"F:\1231\gpt2-beater"
PY = sys.executable


def run(args, out_json):
    cmd = [PY, "-u", os.path.join(BASE, "eval", "eval_bpb.py")] + args + ["--json-out", out_json]
    print("[compare] " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    tail = [l for l in p.stdout.strip().splitlines() if l.startswith("[eval] RESULT")]
    if not tail:
        print(p.stdout[-2000:])
        print(p.stderr[-2000:])
        raise SystemExit(f"eval failed: {args}")
    return json.loads(tail[-1][len("[eval] RESULT "):])


def main():
    # shipped weights first (compact fp16), then the fp32 training-state archive
    ckpt = None
    for cand in ("model_fp16.pt", "model_final.pt", "model.pt"):
        p = os.path.join(BASE, "out", cand)
        if os.path.exists(p):
            ckpt = p
            break
    if ckpt is None:
        ckpt = os.path.join(BASE, "out_smoke", "model.pt")
    res = {"ours": {}, "gpt2": {}}
    sets = {
        "wikitext103_test": os.path.join(BASE, "data", "raw", "wikitext103_test.txt"),
        # NOTE: must be the newline-preserving export (prep.py raw --keep-newlines,
        # train/prep.py:63). The legacy flattened export made our model look much
        # worse than it is, because the training bins keep newlines.
        "heldout_fineweb": os.path.join(BASE, "data", "raw", "heldout_fw_nl.txt"),
    }
    for name, text in sets.items():
        res["ours"][name] = run(
            ["--which", "ours", "--ckpt", ckpt, "--text", text, "--ctx", "1024", "--batch", "4"],
            os.path.join(BASE, "data", f"eval_ours_{name}.json"))
        res["gpt2"][name] = run(
            ["--which", "gpt2", "--text", text, "--ctx", "1024", "--batch", "4"],
            os.path.join(BASE, "data", f"eval_gpt2_{name}.json"))

    print("\n" + "=" * 78)
    print(f"{'dataset':<20} {'model':<6} {'BPB':>9} {'PPL':>9} {'ce/tok':>9} {'bytes/tok':>10}")
    print("-" * 78)
    for name in sets:
        for who in ("gpt2", "ours"):
            r = res[who][name]
            print(f"{name:<20} {who:<6} {r['bpb']:>9.4f} {r['ppl']:>9.2f} "
                  f"{r['ce_per_token']:>9.4f} {r['bytes']/r['tokens']:>10.3f}")
    print("=" * 78)
    verdicts = []
    for name in sets:
        a, b = res["ours"][name]["bpb"], res["gpt2"][name]["bpb"]
        win = a < b
        verdicts.append(win)
        print(f"{name}: BPB ours {a:.4f} vs gpt2 {b:.4f} -> "
              f"{'WIN' if win else 'LOSE'} ({100*(b-a)/b:+.2f}%)")
    pplv = []
    for name in sets:
        a, b = res["ours"][name]["ppl"], res["gpt2"][name]["ppl"]
        win = a < b
        pplv.append(win)
        print(f"{name}: PPL ours {a:.2f} vs gpt2 {b:.2f} -> "
              f"{'WIN' if win else 'LOSE'} ({100*(b-a)/b:+.2f}%)")
    print("OVERALL:", "WIN BOTH" if (all(verdicts) and all(pplv)) else
          ("BPB BOTH / PPL PARTIAL" if all(verdicts) else "NOT YET"))
    with open(os.path.join(BASE, "data", "compare_result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
