#include "msnorm/msnorm.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    unsigned mask = 0xffffffffu;
    v += __shfl_down_sync(mask, v, 16);
    v += __shfl_down_sync(mask, v, 8);
    v += __shfl_down_sync(mask, v, 4);
    v += __shfl_down_sync(mask, v, 2);
    v += __shfl_down_sync(mask, v, 1);
    return v;
}

static __host__ __device__ __forceinline__ bool is_aligned_16(const void* p) {
    return ((uintptr_t)p & 0xF) == 0;
}

// -------------------- Scalar kernel (fallback) --------------------
__global__ void rmsnorm_fwd_kernel_warpshuffle_scalar(const float* __restrict__ x,
                                                      const float* __restrict__ w,
                                                      float* __restrict__ y,
                                                      int M, int D, float eps) {
    int row = (int)blockIdx.x;
    if (row >= M) return;

    const float* xr = x + (size_t)row * D;
    float* yr = y + (size_t)row * D;

    float local = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        local += v * v;
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float wsum = warp_reduce_sum(local);

    __shared__ float warp_sums[32];
    __shared__ float inv_rms_shared;

    int num_warps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        warp_sums[warp] = wsum;
    }
    __syncthreads();

    if (warp == 0) {
        float block_sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            float mean = block_sum / (float)D;
            inv_rms_shared = rsqrtf(mean + eps);
        }
    }
    __syncthreads();

    float inv_rms = inv_rms_shared;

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

// -------------------- float4 vectorized kernel --------------------
// Requirements: D % 4 == 0 and x/y/(w) pointers are 16-byte aligned.
__global__ void rmsnorm_fwd_kernel_warpshuffle_vec4(const float4* __restrict__ x4,
                                                    const float4* __restrict__ w4,
                                                    float4* __restrict__ y4,
                                                    int M, int D4, int D, float eps) {
    int row = (int)blockIdx.x;
    if (row >= M) return;

    const float4* xr4 = x4 + (size_t)row * D4;
    float4* yr4 = y4 + (size_t)row * D4;

    // sum squares using float4 loads
    float local = 0.0f;
    for (int j = threadIdx.x; j < D4; j += blockDim.x) {
        float4 v = xr4[j];
        local += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float wsum = warp_reduce_sum(local);

    __shared__ float warp_sums[32];
    __shared__ float inv_rms_shared;

    int num_warps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        warp_sums[warp] = wsum;
    }
    __syncthreads();

    if (warp == 0) {
        float block_sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            float mean = block_sum / (float)D;
            inv_rms_shared = rsqrtf(mean + eps);
        }
    }
    __syncthreads();

    float inv_rms = inv_rms_shared;

    if (w4) {
        for (int j = threadIdx.x; j < D4; j += blockDim.x) {
            float4 v = xr4[j];
            float4 g = w4[j];
            float4 o;
            o.x = v.x * inv_rms * g.x;
            o.y = v.y * inv_rms * g.y;
            o.z = v.z * inv_rms * g.z;
            o.w = v.w * inv_rms * g.w;
            yr4[j] = o;
        }
    } else {
        for (int j = threadIdx.x; j < D4; j += blockDim.x) {
            float4 v = xr4[j];
            float4 o;
            o.x = v.x * inv_rms;
            o.y = v.y * inv_rms;
            o.z = v.z * inv_rms;
            o.w = v.w * inv_rms;
            yr4[j] = o;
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

    TORCH_CHECK(block_size == 32 || block_size == 64 || block_size == 128 || block_size == 256 || block_size == 512,
                "block_size must be one of {32,64,128,256,512}");
    TORCH_CHECK((block_size % 32) == 0, "block_size must be multiple of 32");

    const int D = (int)x.size(-1);
    TORCH_CHECK(D > 0, "last dim must be > 0");

    const float* wptr = nullptr;
    bool has_w = (weight.defined() && weight.numel() > 0);
    if (has_w) {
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

    // vec4 dispatch condition
    bool can_vec4 = (D % 4 == 0) &&
                    is_aligned_16(xptr) &&
                    is_aligned_16(yptr) &&
                    (!has_w || is_aligned_16(wptr));

    if (can_vec4) {
        int D4 = D / 4;
        const float4* x4 = reinterpret_cast<const float4*>(xptr);
        float4* y4 = reinterpret_cast<float4*>(yptr);
        const float4* w4 = has_w ? reinterpret_cast<const float4*>(wptr) : nullptr;

        rmsnorm_fwd_kernel_warpshuffle_vec4<<<grid, block>>>(x4, w4, y4, M, D4, D, (float)eps);
    } else {
        rmsnorm_fwd_kernel_warpshuffle_scalar<<<grid, block>>>(xptr, wptr, yptr, M, D, (float)eps);
    }

    check_launch();
    return y;
}