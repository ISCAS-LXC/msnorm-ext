import torch
import msnorm_ext

def compare(shape=(4096, 1024), eps=1e-5, seed=0, use_weight=True):
    torch.manual_seed(seed)

    x_cpu = torch.randn(*shape, device="cpu", dtype=torch.float32)
    w_cpu = torch.randn(shape[-1], device="cpu", dtype=torch.float32) if use_weight else torch.Tensor()

    # CPU reference
    y_cpu = msnorm_ext.msnorm_forward_cpu(x_cpu, w_cpu, eps)

    # CUDA
    x_gpu = x_cpu.cuda()
    w_gpu = w_cpu.cuda() if w_cpu.numel() > 0 else torch.Tensor()
    y_gpu = msnorm_ext.msnorm_forward(x_gpu, w_gpu, eps).cpu()

    max_err = (y_cpu - y_gpu).abs().max().item()
    print(f"shape={shape} weight={use_weight} max_err={max_err:.3e}")

if __name__ == "__main__":
    compare((2,3,4), seed=0, use_weight=True)
    compare((8192,1024), seed=1, use_weight=True)
    compare((4096,4096), seed=2, use_weight=True)
    compare((8192,1024), seed=3, use_weight=False)