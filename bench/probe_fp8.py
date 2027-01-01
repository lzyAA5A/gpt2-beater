"""Find a working torch._scaled_mm call convention on this torch/GPU, then compare
bf16 vs fp8 GEMM throughput on our shapes."""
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


def mk(M, K, N, dev="cuda"):
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    b = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
    sa = a.float().abs().max() / 448.0
    sb = b.float().abs().max() / 448.0
    a8 = (a.float() / sa).to(torch.float8_e4m3fn)
    b8 = (b.float() / sb).to(torch.float8_e4m3fn)
    return a, b, sa, sb, a8, b8


def try_variants(M, K, N):
    a, b, sa, sb, a8, b8 = mk(M, K, N)
    ref = (a @ b).float()
    variants = {
        "b8 [K,N] row-major": lambda: torch._scaled_mm(a8, b8, scale_a=sa, scale_b=sb,
                                                       out_dtype=torch.bfloat16),
        "b8.t() [N,K] contig": lambda: torch._scaled_mm(a8, b8.t().contiguous(),
                                                        scale_a=sa, scale_b=sb,
                                                        out_dtype=torch.bfloat16),
    }
    print(f"--- shape {M}x{K}x{N} ---")
    t_bf16 = bench(lambda: a @ b)
    print(f"  bf16 {t_bf16*1e3:.3f} ms ({2*M*K*N/(t_bf16*1e12):.1f} TFLOP/s)")
    for name, fn in variants.items():
        try:
            got = fn()
            rel = ((got.float() - ref).norm() / ref.norm()).item()
            t = bench(fn)
            print(f"  fp8  {name:22s} {t*1e3:.3f} ms ({2*M*K*N/(t*1e12):.1f} TFLOP/s) "
                  f"{t_bf16/t:.2f}x  rel.err {rel:.4f}")
        except Exception as e:  # noqa: BLE001
            print(f"  fp8  {name:22s} FAILED: {type(e).__name__}: {str(e)[:100]}")


if __name__ == "__main__":
    print("torch", torch.__version__, "cap", torch.cuda.get_device_capability())
    for M, K, N in [(8192, 640, 1728), (8192, 1728, 640), (8192, 640, 640), (2048, 640, 320)]:
        try_variants(M, K, N)
