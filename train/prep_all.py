"""Tokenize the fineweb-edu shards in parallel (one process per shard).

  shard 0,1,2 -> data/tok/train_000.bin ... (training stream)
  shard 3     -> data/tok/val_003.bin      (held-out shard, never trained on)
"""
import os
import subprocess
import sys
import time

SHARDS = {
    0: "train_000",
    1: "train_001",
    2: "train_002",
    3: "val_003",
}


def main():
    base = r"F:\1231\gpt2-beater"
    tok = os.path.join(base, "data", "tok", "tok.json")
    outdir = os.path.join(base, "data", "tok")
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ)
    env["TOKENIZERS_PARALLELISM"] = "true"
    env["RAYON_NUM_THREADS"] = "4"

    procs = []
    t0 = time.time()
    for i, prefix in SHARDS.items():
        parquet = os.path.join(base, "data", "fw", f"{i:03d}_00000.parquet")
        cmd = [sys.executable, "-u", os.path.join(here, "prep.py"), "tokens",
               "--parquet", parquet, "--tok", tok, "--out", outdir,
               "--prefix", prefix, "--chunk-docs", "512"]
        log = open(os.path.join(base, "data", f"tok_{prefix}.log"), "w", encoding="utf-8")
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        procs.append((prefix, p, log))
        print(f"[all] started {prefix}", flush=True)

    rc_all = 0
    for prefix, p, log in procs:
        rc = p.wait()
        log.close()
        rc_all = rc_all or rc
        print(f"[all] {prefix} rc={rc} elapsed={time.time()-t0:.0f}s", flush=True)

    bins = sorted(f for f in os.listdir(outdir) if f.endswith(".bin"))
    total = 0
    for b in bins:
        sz = os.path.getsize(os.path.join(outdir, b))
        total += sz // 2
        print(f"[all] {b} {sz/1e9:.2f} GB = {sz/2/1e9:.3f}B tokens", flush=True)
    print(f"[all] total {total/1e9:.3f}B tokens in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
