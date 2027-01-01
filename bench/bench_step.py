"""Find the fastest training step configuration on this 8 GB card (bf16).

Measures tokens/s and peak GPU memory for: micro-batch 4/6/8, with and without
torch.compile, and with grad-checkpointing for a bigger micro-batch.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
from model import Config, Llama  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--grad-ckpt", type=int, default=0)
    ap.add_argument("--loss-chunk", type=int, default=512)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    m = Llama(Config(seq_len=args.seq)).to(dev)
    m.grad_ckpt = args.grad_ckpt
    if args.compile:
        m = torch.compile(m, mode="max-autotune-no-cudagraphs")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    x = torch.randint(0, 32768, (args.micro, args.seq), device=dev)

    def step():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = m(x, x, loss_chunk=args.loss_chunk)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(args.n):
        step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / args.n
    tok = args.micro * args.seq
    flops = 6 * m.num_params() * tok if hasattr(m, "num_params") else 0
    print(f"micro={args.micro:2d} seq={args.seq} compile={int(args.compile)} "
          f"gckpt={int(args.grad_ckpt)} chunk={args.loss_chunk}: "
          f"{dt*1e3:6.0f} ms/step  {tok/dt:7.0f} tok/s  "
          f"{flops/dt/1e12:5.1f} TFLOPS  peak {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")


if __name__ == "__main__":
    main()
