"""Is FP8 actually faster than BF16 on this RTX 5060 (sm_120) for OUR matmul shapes?

Only the GEMMs matter: training throughput = 6 * params * tokens, dominated by the
MLP (640->1728->640, 3x) and attention projections (640->640).

We compare:
  bf16 GEMM            : torch.matmul in bfloat16 (tensor cores, fp32 accum)
  fp8 GEMM (per-tensor): torch._scaled_mm with float8_e4m3fn + scalar scales
Shapes: A [M=8192, K=640] x B [640, N=1728]   (M = micro_batch*seq or a chunk)
"""
import time

import torch


def bench(fn, n=30, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    print(f"device: {torch.cuda.get_device_name(0)}  cap {torch.cuda.get_device_capability()}")

    for (M, K, N) in [(8192, 640, 1728), (8192, 1728, 640), (8192, 640, 640), (1024, 640, 1728)]:
        a16 = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        b16 = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
        t_bf16 = bench(lambda: a16 @ b16)

        # fp8 per-tensor dynamic scaling
        a32, b32 = a16.float(), b16.float()
        sa = a32.abs().max() / 448.0
        sb = b32.abs().max() / 448.0
        a8 = (a32 / sa).to(torch.float8_e4m3fn)
        b8 = (b32 / sb).to(torch.float8_e4m3fn)
        bt8 = b8.t().contiguous()
        out_dtype = torch.bfloat16
        try:
            t_fp8 = bench(lambda: torch._scaled_mm(a8, bt8, scale_a=sa, scale_b=sb,
                                                   out_dtype=out_dtype))
            ref = a16 @ b16
            got = torch._scaled_mm(a8, bt8, scale_a=sa, scale_b=sb, out_dtype=out_dtype)
            rel = (got.float() - ref.float()).norm() / ref.float().norm()
            print(f"[{M:5d}x{K:4d}x{N:4d}] bf16 {t_bf16*1e3:7.3f} ms  fp8 {t_fp8*1e3:7.3f} ms  "
                  f"speedup {t_bf16/t_fp8:4.2f}x  rel.err {rel:.4f}")
        except Exception as e:  # noqa: BLE001
            print(f"[{M:5d}x{K:4d}x{N:4d}] bf16 {t_bf16*1e3:7.3f} ms  fp8 FAILED: "
                  f"{type(e).__name__}: {str(e)[:120]}")

    # whole-layer check: is the model even GEMM bound? time a full fwd+bwd of our model
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
    from model import Config, Llama
    m = Llama(Config()).to(dev)
    x = torch.randint(0, 32768, (8, 1024), device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)

    def step():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = m(x, x, loss_chunk=512)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    t = bench(step, n=10, warmup=3)
    tok = 8 * 1024
    print(f"\nfull model step (micro 8 x seq 1024 = {tok} tok): {t*1000:.0f} ms "
          f"-> {tok/t:.0f} tok/s  ({6*m.num_params()*tok/t/1e12:.1f} TFLOPS effective)")
    print(f"peak memory: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")


if __name__ == "__main__":
    main()
