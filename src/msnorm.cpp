#include "msnorm/msnorm.h"
#include <ATen/ATen.h>
#include <cmath>

torch::Tensor msnorm_forward_cpu(torch::Tensor x,
                                 torch::Tensor weight,
                                 double eps) {
    TORCH_CHECK(x.device().is_cpu(), "x must be on CPU");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32 for now");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous for now");

    if (weight.defined() && weight.numel() > 0) {
        TORCH_CHECK(weight.device().is_cpu(), "weight must be on CPU");
        TORCH_CHECK(weight.dtype() == torch::kFloat32, "weight must be float32 for now");
        TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous for now");
    }

    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dim");
    const auto D = x.size(-1);
    TORCH_CHECK(D > 0, "last dim must be > 0");

    if (weight.defined() && weight.numel() > 0) {
        TORCH_CHECK(weight.dim() == 1 && weight.size(0) == D,
                    "weight must be shape [D] to match x.size(-1)");
    }

    auto y = torch::empty_like(x);
    auto x2 = x.view({-1, D});  // [M, D]
    auto y2 = y.view({-1, D});
    const int64_t M = x2.size(0);

    const float* xptr = x2.data_ptr<float>();
    float* yptr = y2.data_ptr<float>();
    const float* wptr = (weight.defined() && weight.numel() > 0) ? weight.data_ptr<float>() : nullptr;

    for (int64_t m = 0; m < M; ++m) {
        const float* row = xptr + m * D;
        float* out = yptr + m * D;

        double sumsq = 0.0;
        for (int64_t i = 0; i < D; ++i) {
            const double v = row[i];
            sumsq += v * v;
        }
        const double mean = sumsq / double(D);
        const float inv_rms = 1.0f / std::sqrt(float(mean + eps));

        if (!wptr) {
            for (int64_t i = 0; i < D; ++i) out[i] = row[i] * inv_rms;
        } else {
            for (int64_t i = 0; i < D; ++i) out[i] = row[i] * inv_rms * wptr[i];
        }
    }

    return y;
}

torch::Tensor msnorm_forward(torch::Tensor x,
                             torch::Tensor weight,
                             double eps,
                             int block_size) {
    if (x.is_cuda()) {
        return msnorm_forward_cuda(x, weight, eps, block_size);
    }
    // CPU path ignores block_size
    return msnorm_forward_cpu(x, weight, eps);
}
