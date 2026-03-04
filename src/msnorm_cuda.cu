#include "msnorm/msnorm.h"
#include <cuda.h>
#include <cuda_runtime.h>

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    // full mask for warp
    unsigned mask = 0xffffffffu;
    // 32-thread warp reduction
    v += __shfl_down_sync(mask, v, 16);
    v += __shfl_down_sync(mask, v, 8);
    v += __shfl_down_sync(mask, v, 4);
    v += __shfl_down_sync(mask, v, 2);
    v += __shfl_down_sync(mask, v, 1);
    return v;
}

__global__ void rmsnorm_fwd_kernel_warpshuffle(const float* __restrict__ x,
                                               const float* __restrict__ w,
                                               float* __restrict__ y,
                                               int M, int D, float eps) {
    int row = (int)blockIdx.x;
    if (row >= M) return;

    const float* xr = x + (size_t)row * D;
    float* yr = y + (size_t)row * D;

    // 1) partial sumsq per thread
    float local = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        local += v * v;
    }

    // 2) warp reduce
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float wsum = warp_reduce_sum(local);

    // 3) write each warp sum to shared
    __shared__ float warp_sums[32];     // supports up to 1024 threads (32 warps)
    __shared__ float inv_rms_shared;

    int num_warps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        warp_sums[warp] = wsum;
    }
    __syncthreads();

    // 4) warp0 reduces warp sums
    float block_sum = 0.0f;
    if (warp == 0) {
        block_sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            float mean = block_sum / (float)D;
            inv_rms_shared = rsqrtf(mean + eps);
        }
    }
    __syncthreads();

    float inv_rms = inv_rms_shared;

    // 5) write output in parallel
    if (w) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            yr[i] = xr[i] * inv_rms * w[i];
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            yr[i] = xr[i] * inv_rms;
        }
    }
}

static void check_launch() {
    auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA kernel launch failed: ", cudaGetErrorString(err));
}

torch::Tensor msnorm_forward_cuda(torch::Tensor x,
                                  torch::Tensor weight,
                                  double eps,
                                  int block_size) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32 for now");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous for now");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dim");

    // keep your allowed set; also ensure multiple of 32 for warp shuffle logic
    TORCH_CHECK(block_size == 32 || block_size == 64 || block_size == 128 || block_size == 256 || block_size == 512,
                "block_size must be one of {32,64,128,256,512}");
    TORCH_CHECK((block_size % 32) == 0, "block_size must be multiple of 32");

    const int D = (int)x.size(-1);
    TORCH_CHECK(D > 0, "last dim must be > 0");

    const float* wptr = nullptr;
    if (weight.defined() && weight.numel() > 0) {
        TORCH_CHECK(weight.is_cuda(), "weight must be CUDA");
        TORCH_CHECK(weight.dtype() == torch::kFloat32, "weight must be float32 for now");
        TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous for now");
        TORCH_CHECK(weight.dim() == 1 && (int)weight.size(0) == D, "weight must be [D]");
        wptr = weight.data_ptr<float>();
    }

    auto y = torch::empty_like(x);
    auto x2 = x.view({-1, D});
    auto y2 = y.view({-1, D});
    const int M = (int)x2.size(0);

    const float* xptr = x2.data_ptr<float>();
    float* yptr = y2.data_ptr<float>();

    dim3 grid(M);
    dim3 block(block_size);

    rmsnorm_fwd_kernel_warpshuffle<<<grid, block>>>(xptr, wptr, yptr, M, D, (float)eps);
    check_launch();
    return y;
}