#pragma once
#include <torch/extension.h>

torch::Tensor msnorm_forward_cpu(torch::Tensor x,
                                 torch::Tensor weight,
                                 double eps);

torch::Tensor msnorm_forward_cuda(torch::Tensor x,
                                  torch::Tensor weight,
                                  double eps,
                                  int block_size);

torch::Tensor msnorm_forward(torch::Tensor x,
                             torch::Tensor weight,
                             double eps,
                             int block_size);