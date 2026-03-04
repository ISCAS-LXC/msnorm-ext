import torch
import msnorm_ext

def ref_rmsnorm(x, w=None, eps=1e-5):
    # RMSNorm: y = x * rsqrt(mean(x^2) + eps) * w
    var = (x * x).mean(dim=-1, keepdim=True)
    y = x * torch.rsqrt(var + eps)
    if w is not None:
        y = y * w
    return y

def run_case(shape, eps=1e-5, use_weight=True, seed=0):
    torch.manual_seed(seed)
    x_cpu = torch.randn(*shape, device="cpu", dtype=torch.float32)
    w_cpu = torch.randn(shape[-1], device="cpu", dtype=torch.float32) if use_weight else None

    # Our CPU
    y_cpu = msnorm_ext.msnorm_forward_cpu(x_cpu, w_cpu if w_cpu is not None else torch.Tensor(), eps)

    # Torch ref (CPU)
    y_ref_cpu = ref_rmsnorm(x_cpu, w_cpu, eps)

    max_err_cpu = (y_cpu - y_ref_cpu).abs().max().item()

    # CUDA path
    x_gpu = x_cpu.cuda()
    w_gpu = w_cpu.cuda() if w_cpu is not None else None
    y_gpu = msnorm_ext.msnorm_forward(x_gpu, w_gpu if w_gpu is not None else torch.Tensor(), eps)
    y_ref_gpu = ref_rmsnorm(x_gpu, w_gpu, eps)

    max_err_gpu = (y_gpu - y_ref_gpu).abs().max().item()

    # Cross-check CPU vs CUDA (bring back to CPU)
    max_err_cpu_gpu = (y_gpu.cpu() - y_cpu).abs().max().item()

    print(f"shape={shape} weight={use_weight} eps={eps} "
          f"err_cpu_vs_ref={max_err_cpu:.10f} err_gpu_vs_ref={max_err_gpu:.10f} err_gpu_vs_cpu={max_err_cpu_gpu:.10f}")

    # thresholds: baseline float32, should be very tight
    assert max_err_cpu < 1e-5
    assert max_err_gpu < 1e-5
    assert max_err_cpu_gpu < 1e-5

if __name__ == "__main__":
    torch.set_printoptions(precision=6, sci_mode=False)

    # A few representative shapes
    run_case((2, 3, 4), eps=1e-5, use_weight=True, seed=0)
    run_case((8, 16), eps=1e-5, use_weight=True, seed=1)
    run_case((4, 7, 128), eps=1e-5, use_weight=True, seed=2)
    run_case((2, 5, 1024), eps=1e-5, use_weight=True, seed=3)

    # No weight
    run_case((2, 3, 4), eps=1e-5, use_weight=False, seed=4)
    run_case((4, 7, 128), eps=1e-5, use_weight=False, seed=5)

    print("OK")