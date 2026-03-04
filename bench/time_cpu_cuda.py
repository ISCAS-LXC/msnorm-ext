import os
import time
from datetime import datetime
import torch
import msnorm_ext


def bench_case(M, D, eps=1e-5, use_weight=True,
               cpu_warmup=3, cpu_iters=30,
               gpu_warmup=50, gpu_iters=200):
    torch.manual_seed(0)

    # Prepare inputs on CPU
    x_cpu = torch.randn(M, D, device="cpu", dtype=torch.float32)
    if use_weight:
        w_cpu = torch.randn(D, device="cpu", dtype=torch.float32)
    else:
        w_cpu = torch.Tensor()

    # Prepare inputs on GPU
    x_gpu = x_cpu.cuda()
    if use_weight:
        w_gpu = w_cpu.cuda()
    else:
        w_gpu = torch.Tensor()

    # ---------------- CPU timing ----------------
    for _ in range(cpu_warmup):
        _ = msnorm_ext.msnorm_forward_cpu(x_cpu, w_cpu, eps)

    t0 = time.perf_counter()
    for _ in range(cpu_iters):
        _ = msnorm_ext.msnorm_forward_cpu(x_cpu, w_cpu, eps)
    t1 = time.perf_counter()
    cpu_ms = (t1 - t0) * 1000.0 / cpu_iters

    # ---------------- GPU timing ----------------
    for _ in range(gpu_warmup):
        _ = msnorm_ext.msnorm_forward(x_gpu, w_gpu, eps)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(gpu_iters):
        _ = msnorm_ext.msnorm_forward(x_gpu, w_gpu, eps)
    end.record()
    torch.cuda.synchronize()

    gpu_ms = start.elapsed_time(end) / gpu_iters

    line = f"M={M} D={D} weight={use_weight} CPU={cpu_ms:.3f} ms  CUDA={gpu_ms:.4f} ms"
    return line


def main():
    # 当前脚本目录
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # res 目录
    res_dir = os.path.join(script_dir, "res")
    os.makedirs(res_dir, exist_ok=True)

    # 时间戳文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"time_cpu_cuda_{timestamp}.txt"
    out_path = os.path.join(res_dir, filename)

    lines = []
    lines.append(bench_case(8192, 1024, use_weight=True))
    lines.append(bench_case(4096, 4096, use_weight=True))
    lines.append(bench_case(8192, 1024, use_weight=False))

    with open(out_path, "w", encoding="utf-8") as f:
        for s in lines:
            f.write(s + "\n")

    for s in lines:
        print(s)

    print(f"[written into] {out_path}")


if __name__ == "__main__":
    main()