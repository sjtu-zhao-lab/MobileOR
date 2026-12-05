#include <torch/extension.h>
#include "ssim.h"
#include "masked_ssim.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fusedssim", &fusedssim);
  m.def("fusedssim_backward", &fusedssim_backward);
  // fuse L1 & SSIM
  m.def("fusedl1ssim", &fusedl1ssim);
  m.def("fusedl1ssim_backward", &fusedl1ssim_backward);
  // fuse RGB_L1 & SSIM & Depth_L1
  m.def("fusedloss", &fusedloss);
  m.def("fusedloss_backward", &fusedloss_backward);
  // with tile mask
  m.def("fusedmaskedloss", &fusedmaskedloss);
  m.def("fusedmaskedloss_backward", &fusedmaskedloss_backward);
}
