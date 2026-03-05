# bench/nsys_profile_vs_torch.py
# 用法：
#  1.
#  PYTHONPATH=python nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-memory-usage=true --force-overwrite=true --stats=true /
#  -o /tmp/nsys_vs_torch python3.8 bench/nsys_profile_vs_torch.py 
#  2.
#  RUNDIR=$(ls -dt bench/res/nsys_profile_vs_torch_* | head -1); mv /tmp/nsys_vs_torch.nsys-rep /tmp/nsys_vs_torch.sqlite "$RUNDIR"/ 2>/dev/null; echo "[moved] -> $RUNDIR"
import os
import json
import torch
import msnorm_ext
from datetime import datetime



def torch_rmsnorm(x, w, eps):
    if hasattr(torch.nn.functional, "rms_norm"):
        try:
            return torch.nn.functional.rms_norm(x, (x.size(-1),), w, eps)
        except TypeError:
            return torch.nn.functional.rms_norm(x, (x.size(-1),), eps=eps, weight=w)

    var = (x * x).mean(dim=-1, keepdim=True)
    y = x * torch.rsqrt(var + eps)
    if w is not None:
        y = y * w
    return y


def run_one_combo(x_gpu, w_gpu_or_empty, w_torch_or_none, eps, bs, warmup, iters):
    # warmup (outside NVTX)
    for _ in range(warmup):
        _ = msnorm_ext.msnorm_forward(x_gpu, w_gpu_or_empty, eps, bs)
    for _ in range(warmup):
        _ = torch_rmsnorm(x_gpu, w_torch_or_none, eps)
    torch.cuda.synchronize()

    # profile region: ours
    torch.cuda.nvtx.range_push(f"ours_bs={bs}")
    for _ in range(iters):
        _ = msnorm_ext.msnorm_forward(x_gpu, w_gpu_or_empty, eps, bs)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    # profile region: torch
    torch.cuda.nvtx.range_push("torch_rmsnorm")
    for _ in range(iters):
        _ = torch_rmsnorm(x_gpu, w_torch_or_none, eps)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()


def main():
    eps = 1e-5
    warmup = 20
    iters = 100

    # 保持你的结构：block_sizes + shapes
    block_sizes = [32, 64, 128, 256, 512]
    shapes = [
        (8192, 1024),
        (4096, 4096),
    ]

    # 生成 run 文件夹：bench/res/nsys_profile_vs_torch_YYYYMMDD_HHMMSS/
    script_path = os.path.abspath(__file__)
    script_dir = os.path.dirname(script_path)
    res_dir = os.path.join(script_dir, "res")
    os.makedirs(res_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(script_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(res_dir, f"{base_name}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    meta = {
        "device": torch.cuda.get_device_name(0),
        "eps": eps,
        "warmup": warmup,
        "iters": iters,
        "block_sizes": block_sizes,
        "shapes": shapes,
        "timestamp": timestamp,
        "run_dir": run_dir,
    }

    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    torch.manual_seed(0)

    for use_weight in [True, False]:
        # 给 nsys 标记 weight 段
        torch.cuda.nvtx.range_push(f"weight={use_weight}")

        for shape in shapes:
            D = int(shape[-1])
            x_gpu = torch.randn(*shape, device="cuda", dtype=torch.float32)

            if use_weight:
                w_gpu = torch.randn(D, device="cuda", dtype=torch.float32)
                w_ours = w_gpu
                w_torch = w_gpu
            else:
                w_ours = torch.Tensor()
                w_torch = None

            # 给 nsys 标记 shape 段
            torch.cuda.nvtx.range_push(f"shape={shape}")

            for bs in block_sizes:
                run_one_combo(x_gpu, w_ours, w_torch, eps, bs, warmup, iters)

            torch.cuda.nvtx.range_pop()  # shape

        torch.cuda.nvtx.range_pop()  # weight

    print(f"[written] {run_dir}/meta.json")
    print(f"[run_dir] {run_dir}")


if __name__ == "__main__":
    main()