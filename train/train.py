"""Training loop: bf16/fp8 mixed precision, AdamW, cosine+warmup, resume, eval.

Data: uint16 token shards (train*.bin / val*.bin) -> random windows.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Config, Llama  # noqa: E402


# ---------------------------------------------------------------- data
class Shards:
    """Memory-mapped uint16 token shards; random windows across all of them."""

    def __init__(self, paths, block=2048):
        self.arrs = []
        self.n = []
        self.masks = []          # optional <shard>.mask (uint8, same length) -> loss weights
        for p in paths:
            a = np.memmap(p, dtype=np.uint16, mode="r")
            self.arrs.append(a)
            self.n.append(len(a))
            mp = p + ".mask"
            self.masks.append(np.memmap(mp, dtype=np.uint8, mode="r") if os.path.exists(mp) else None)
        self.total = sum(self.n)
        # weight of each shard proportional to its size
        self.cum = np.cumsum(self.n) / self.total
        self.block = block
        self.has_masks = any(m is not None for m in self.masks)

    def get_batch(self, batch, seq, device, rng, fixed_start=None):
        """Returns (x, y, w) int64/float32 [batch, seq]. fixed_start -> deterministic windows.
        w is None unless the shards carry .mask files (SFT: 1 = count this token in the loss)."""
        x = np.empty((batch, seq), dtype=np.int64)
        y = np.empty((batch, seq), dtype=np.int64)
        w = np.empty((batch, seq), dtype=np.float32) if self.has_masks else None
        for i in range(batch):
            if fixed_start is not None:
                start = fixed_start + i * seq
                si = 0
            else:
                si = int(np.searchsorted(self.cum, rng.random()))
                start = int(rng.integers(0, max(1, self.n[si] - seq - 2)))
            a = self.arrs[si]
            chunk = np.asarray(a[start:start + seq + 1], dtype=np.int64)
            x[i] = chunk[:seq]
            y[i] = chunk[1:seq + 1]
            if w is not None:
                m = self.masks[si]
                w[i] = (np.asarray(m[start:start + seq + 1], dtype=np.float32)[1:seq + 1]
                        if m is not None else 1.0)
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
            None if w is None else torch.from_numpy(w).to(device, non_blocking=True),
        )


# ---------------------------------------------------------------- helpers
def get_lr(it, args):
    if it < args.warmup_iters:
        return args.lr * (it + 1) / args.warmup_iters
    if it >= args.max_iters:
        return args.min_lr
    ratio = (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * ratio))


@torch.no_grad()
def evaluate(model, val, args, device, eval_batches=8):
    """Deterministic: same windows every time (offset 0 of the val shard)."""
    model.eval()
    losses = []
    for b in range(eval_batches):
        x, y, w = val.get_batch(args.micro_batch, args.seq_len, device, None,
                                fixed_start=b * args.micro_batch * args.seq_len)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(x, y, loss_chunk=args.loss_chunk, weights=w)
        losses.append(float(loss))
    model.train()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-glob", default=r"F:\1231\gpt2-beater\data\tok\train_*.bin")
    ap.add_argument("--val-glob", default=r"F:\1231\gpt2-beater\data\tok\val_*.bin")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-iters", type=int, default=30000)
    ap.add_argument("--warmup-iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--loss-chunk", type=int, default=512)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--fp8", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--init-from", default="")
    ap.add_argument("--dim", type=int, default=640)
    ap.add_argument("--n-layer", type=int, default=14)
    ap.add_argument("--n-head", type=int, default=10)
    ap.add_argument("--n-kv-head", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=1728)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    import glob

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = Config(dim=args.dim, n_layer=args.n_layer, n_head=args.n_head,
                 n_kv_head=args.n_kv_head, hidden=args.hidden, vocab=args.vocab,
                 seq_len=args.seq_len)
    model = Llama(cfg).to(device)

    train_paths = sorted(glob.glob(args.train_glob))
    val_paths = sorted(glob.glob(args.val_glob))
    assert train_paths, f"no train shards for {args.train_glob}"
    train_data = Shards(train_paths)
    val_data = Shards(val_paths) if val_paths else None
    print(f"[train] params={model.num_params():,} non_emb={model.num_params(non_emb=True):,}", flush=True)
    print(f"[train] train tokens={train_data.total/1e9:.3f}B shards={len(train_paths)} "
          f"val tokens={(val_data.total/1e9 if val_data else 0):.3f}B", flush=True)
    print(f"[train] seq={args.seq_len} micro={args.micro_batch} accum={args.grad_accum} "
          f"tokens/iter={args.seq_len*args.micro_batch*args.grad_accum}", flush=True)

    if args.grad_ckpt:
        model.grad_ckpt = True
        print("[train] grad ckpt enabled", flush=True)

    if args.fp8:
        try:
            import torchao
            from torchao.float8 import convert_to_float8_training
            convert_to_float8_training(model)
            print(f"[train] FP8 training enabled via torchao {torchao.__version__}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[train] FP8 requested but unavailable ({type(e).__name__}: {e}); staying bf16", flush=True)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, args.beta2), eps=1e-8,
        weight_decay=args.weight_decay, fused=(device == "cuda"),
    )

    iter_num, best_val = 0, float("inf")
    if args.init_from and os.path.exists(args.init_from):
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception as e:  # noqa: BLE001
                print(f"[train] optimizer state not loaded: {e}", flush=True)
        iter_num = ck.get("iter_num", 0)
        best_val = ck.get("best_val", float("inf"))
        print(f"[train] resumed from {args.init_from} at iter {iter_num} best_val {best_val:.4f}", flush=True)

    rng = np.random.default_rng(args.seed + iter_num)
    model.train()
    t0 = time.time()
    t_last = t0
    tokens_done = iter_num * args.seq_len * args.micro_batch * args.grad_accum
    running = None
    while iter_num < args.max_iters:
        lr = get_lr(iter_num, args)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            x, y, w = train_data.get_batch(args.micro_batch, args.seq_len, device, rng)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(x, y, loss_chunk=args.loss_chunk, weights=w)
            (loss / args.grad_accum).backward()
            loss_acc += float(loss)
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        iter_num += 1
        tokens_done += args.seq_len * args.micro_batch * args.grad_accum
        loss_val = loss_acc / args.grad_accum
        running = loss_val if running is None else 0.9 * running + 0.1 * loss_val

        if iter_num % args.log_every == 0:
            now = time.time()
            dt = now - t_last
            t_last = now
            tps = args.seq_len * args.micro_batch * args.grad_accum * args.log_every / dt
            el = now - t0
            eta = (args.max_iters - iter_num) * (args.seq_len * args.micro_batch * args.grad_accum) / tps / 3600
            print(f"[train] iter {iter_num}/{args.max_iters} loss {loss_val:.4f} "
                  f"smooth {running:.4f} lr {lr:.2e} {tps/1000:.1f}k tok/s "
                  f"elapsed {el/60:.1f}m eta {eta:.1f}h", flush=True)

        if val_data is not None and iter_num % args.eval_every == 0:
            vl = evaluate(model, val_data, args, device, args.eval_batches)
            print(f"[train] eval iter {iter_num} val_loss {vl:.4f} ppl {math.exp(vl):.2f}", flush=True)
            if vl < best_val:
                best_val = vl
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                            "iter_num": iter_num, "best_val": best_val},
                           os.path.join(args.out, "model.pt"))
                print(f"[train] saved best model (val {vl:.4f})", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "cfg": cfg.__dict__,
                        "iter_num": iter_num, "best_val": best_val},
                       os.path.join(args.out, "ckpt.pt"))

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "iter_num": iter_num,
                "best_val": best_val}, os.path.join(args.out, "model.pt"))
    total_h = (time.time() - t0) / 3600
    print(f"[train] done iter {iter_num} tokens {tokens_done/1e9:.3f}B in {total_h:.2f}h", flush=True)
    print(f"[train] done", flush=True)


if __name__ == "__main__":
    main()
