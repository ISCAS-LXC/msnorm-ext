# bench/bench_vs_torch_rmsnorm.py
import os
import json
import torch
import msnorm_ext
from datetime import datetime

def torch_rmsnorm(x, w, eps):
    # Prefer official rms_norm if exists; otherwise fallback
    if hasattr(torch.nn.functional, "rms_norm"):
        try:
            # common signature: (x, normalized_shape, weight, eps)
            return torch.nn.functional.rms_norm(x, (x.size(-1),), w, eps)
        except TypeError:
            # some versions: (x, normalized_shape, eps=..., weight=...)
            return torch.nn.functional.rms_norm(x, (x.size(-1),), eps=eps, weight=w)
    # Manual fallback
    var = (x * x).mean(dim=-1, keepdim=True)
    y = x * torch.rsqrt(var + eps)
    if w is not None:
        y = y * w
    return y

def max_err_ours_vs_torch(x_gpu, w_gpu_or_empty, eps, block_size):
    y_ours = msnorm_ext.msnorm_forward(x_gpu, w_gpu_or_empty, eps, block_size)
    w_torch = w_gpu_or_empty if (w_gpu_or_empty is not None and w_gpu_or_empty.numel() > 0) else None
    y_ref = torch_rmsnorm(x_gpu, w_torch, eps)
    return (y_ours - y_ref).abs().max().item()

def time_ours_ms(x_gpu, w_gpu_or_empty, eps, block_size, warmup, iters):
    for _ in range(warmup):
        _ = msnorm_ext.msnorm_forward(x_gpu, w_gpu_or_empty, eps, block_size)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        _ = msnorm_ext.msnorm_forward(x_gpu, w_gpu_or_empty, eps, block_size)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters

def time_torch_ms(x_gpu, w_torch_or_none, eps, warmup, iters):
    for _ in range(warmup):
        _ = torch_rmsnorm(x_gpu, w_torch_or_none, eps)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        _ = torch_rmsnorm(x_gpu, w_torch_or_none, eps)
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

    script_path = os.path.abspath(__file__)
    script_dir = os.path.dirname(script_path)
    res_dir = os.path.join(script_dir, "res")
    os.makedirs(res_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(script_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_txt = os.path.join(res_dir, f"{base_name}_{timestamp}.txt")
    out_json = os.path.join(res_dir, f"{base_name}_{timestamp}.json")

    device = torch.cuda.get_device_name(0)

    lines = []
    lines.append(f"device={device}")
    lines.append(f"eps={eps} thresh={thresh}")
    lines.append(f"warmup={warmup} iters={iters}")
    lines.append("")

    ok = True
    torch.manual_seed(0)

    # JSON payload (structured)
    payload = {
        "meta": {
            "device": device,
            "eps": eps,
            "thresh": thresh,
            "warmup": warmup,
            "iters": iters,
            "block_sizes": block_sizes,
            "shapes": shapes,
            "timestamp": timestamp,
        },
        "results": {
            "weight_true": [],
            "weight_false": [],
        }
    }

    for use_weight in [True, False]:
        lines.append(f"[weight={use_weight}]")
        json_bucket = "weight_true" if use_weight else "weight_false"

        for shape in shapes:
            D = int(shape[-1])

            # build inputs on GPU
            x_gpu = torch.randn(*shape, device="cuda", dtype=torch.float32)
            if use_weight:
                w_gpu = torch.randn(D, device="cuda", dtype=torch.float32)
                w_empty = w_gpu  # for our API
                w_torch = w_gpu
            else:
                w_empty = torch.Tensor()  # our API: empty tensor means no weight
                w_torch = None

            gb = approx_gbytes_per_call(shape, use_weight)
            lines.append(f"shape={shape} approx_bytes={gb:.6f} GB/call")

            shape_entry = {
                "shape": list(shape),
                "approx_gb_per_call": gb,
                "rows": []
            }

            for bs in block_sizes:
                # correctness
                err = max_err_ours_vs_torch(x_gpu, w_empty, eps, bs)
                if err >= thresh:
                    ok = False

                # timing
                ours_ms = time_ours_ms(x_gpu, w_empty, eps, bs, warmup, iters)
                torch_ms = time_torch_ms(x_gpu, w_torch, eps, warmup, iters)
                speedup = (torch_ms / ours_ms) if ours_ms > 0 else 0.0

                ours_bw = (gb / (ours_ms / 1000.0)) if ours_ms > 0 else 0.0
                torch_bw = (gb / (torch_ms / 1000.0)) if torch_ms > 0 else 0.0

                lines.append(
                    f"  bs={bs:>3}  ours={ours_ms:.4f} ms ({ours_bw:.2f} GB/s)  "
                    f"torch={torch_ms:.4f} ms ({torch_bw:.2f} GB/s)  "
                    f"speedup={speedup:.2f}x  max_err={err:.3e}"
                )

                shape_entry["rows"].append({
                    "block_size": bs,
                    "ours_ms": ours_ms,
                    "torch_ms": torch_ms,
                    "speedup": speedup,
                    "ours_gbps": ours_bw,
                    "torch_gbps": torch_bw,
                    "max_err": err,
                })

            payload["results"][json_bucket].append(shape_entry)
            lines.append("")

        lines.append("")

    lines.append("RESULT: OK" if ok else "RESULT: FAIL")

    # Write TXT
    with open(out_txt, "w", encoding="utf-8") as f:
        for s in lines:
            f.write(s + "\n")

    # Write JSON
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Print to console
    for s in lines:
        print(s)
    print(f"[written] {out_txt}")
    print(f"[written] {out_json}")

    if not ok:
        raise SystemExit(1)

if __name__ == "__main__":
    main()