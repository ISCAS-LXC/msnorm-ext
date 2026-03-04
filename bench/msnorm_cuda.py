import os
import time
from datetime import datetime
import torch
import msnorm_ext

def make_inputs(shape, use_weight, seed):
    torch.manual_seed(seed)
    x_cpu = torch.randn(*shape, device="cpu", dtype=torch.float32)
    if use_weight:
        w_cpu = torch.randn(shape[-1], device="cpu", dtype=torch.float32)
    else:
        w_cpu = torch.Tensor()
    return x_cpu, w_cpu

def max_err_cpu_vs_cuda(shape, block_size, eps, use_weight, seed):
    x_cpu, w_cpu = make_inputs(shape, use_weight, seed)

    y_cpu = msnorm_ext.msnorm_forward_cpu(x_cpu, w_cpu, eps)

    x_gpu = x_cpu.cuda()
    if use_weight and w_cpu.numel() > 0:
        w_gpu = w_cpu.cuda()
    else:
        w_gpu = torch.Tensor()

    y_gpu = msnorm_ext.msnorm_forward(x_gpu, w_gpu, eps, block_size).cpu()
    return (y_cpu - y_gpu).abs().max().item()

def time_cuda_ms(shape, block_size, eps, use_weight, seed, warmup, iters):
    x_cpu, w_cpu = make_inputs(shape, use_weight, seed)
    x_gpu = x_cpu.cuda()
    if use_weight and w_cpu.numel() > 0:
        w_gpu = w_cpu.cuda()
    else:
        w_gpu = torch.Tensor()

    for _ in range(warmup):
        _ = msnorm_ext.msnorm_forward(x_gpu, w_gpu, eps, block_size)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        _ = msnorm_ext.msnorm_forward(x_gpu, w_gpu, eps, block_size)
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / iters

def approx_gbytes_per_call(shape, use_weight):
    numel = 1
    for s in shape:
        numel *= int(s)
    x_bytes = numel * 4
    y_bytes = numel * 4
    w_bytes = (int(shape[-1]) * 4) if use_weight else 0
    return (x_bytes + y_bytes + w_bytes) / 1e9

def main():
    script_path = os.path.abspath(__file__)
    script_dir = os.path.dirname(script_path)

    # ===== 修改开始：输出到 bench/res 并加时间戳 =====
    res_dir = os.path.join(script_dir, "res")
    os.makedirs(res_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(script_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(res_dir, f"{base_name}_{timestamp}.txt")
    # ===== 修改结束 =====

    device = torch.cuda.get_device_name(0)
    eps = 1e-5
    thresh = 1e-5

    warmup = 50
    iters = 200

    block_sizes = [32, 64, 128, 256, 512]

    shapes = [
        (2, 3, 4),
        (4, 7, 128),
        (2, 5, 1024),
        (8192, 1024),
        (4096, 4096),
    ]

    lines = []
    lines.append(f"device={device}")
    lines.append(f"eps={eps} thresh={thresh}")
    lines.append(f"warmup={warmup} iters={iters}")
    lines.append("")

    ok = True

    for use_weight in [True, False]:
        lines.append(f"[weight={use_weight}]")
        for shape in shapes:
            gb = approx_gbytes_per_call(shape, use_weight)
            lines.append(f"shape={shape} approx_bytes={gb:.6f} GB/call")

            for bs in block_sizes:
                err = max_err_cpu_vs_cuda(shape, bs, eps, use_weight, seed=0)
                if err >= thresh:
                    ok = False

                ms = time_cuda_ms(shape, bs, eps, use_weight, seed=0, warmup=warmup, iters=iters)
                gbps = (gb / (ms / 1000.0)) if ms > 0 else 0.0

                lines.append(
                    f"  bs={bs:>3}  cuda={ms:.4f} ms  approx_bw={gbps:.2f} GB/s  max_err={err:.3e}"
                )

            lines.append("")

        lines.append("")

    lines.append("RESULT: OK" if ok else "RESULT: FAIL")

    with open(out_path, "w", encoding="utf-8") as f:
        for s in lines:
            f.write(s + "\n")

    for s in lines:
        print(s)
    print(f"[written] {out_path}")

    if not ok:
        raise SystemExit(1)

if __name__ == "__main__":
    main()