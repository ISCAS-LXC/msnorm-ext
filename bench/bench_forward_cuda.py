import time
import torch
import msnorm_ext

## gpu运行时间 block=default

def bench(M=4096, D=1024, iters=200, warmup=50):
    x = torch.randn(M, D, device="cuda", dtype=torch.float32)
    w = torch.randn(D, device="cuda", dtype=torch.float32)
    eps = 1e-5

    # warmup
    for _ in range(warmup):
        y = msnorm_ext.msnorm_forward(x, w, eps)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        y = msnorm_ext.msnorm_forward(x, w, eps)
    end.record()
    torch.cuda.synchronize()

    ms = start.elapsed_time(end) / iters
    gb = (x.numel() + y.numel() + w.numel()) * 4 / 1e9  # rough bytes touched
    print(f"M={M} D={D} avg={ms:.4f} ms  approx_bytes={gb:.3f} GB per call")

if __name__ == "__main__":
    bench(M=8192, D=1024)
    bench(M=4096, D=4096)