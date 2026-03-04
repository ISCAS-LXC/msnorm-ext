#include <pybind11/pybind11.h>
#include "msnorm/msnorm.h"

namespace py = pybind11;

PYBIND11_MODULE(_msnorm_ext, m) {
    m.doc() = "MSNorm extension (CPU + CUDA forward, configurable blocksize)";

    // Unified dispatch entry
    m.def("msnorm_forward", &msnorm_forward,
          py::arg("x"),
          py::arg("weight") = torch::Tensor(),
          py::arg("eps") = 1e-5,
          py::arg("block_size") = 256);

    // Keep CPU entry for reference
    m.def("msnorm_forward_cpu", &msnorm_forward_cpu,
          py::arg("x"),
          py::arg("weight") = torch::Tensor(),
          py::arg("eps") = 1e-5);
}