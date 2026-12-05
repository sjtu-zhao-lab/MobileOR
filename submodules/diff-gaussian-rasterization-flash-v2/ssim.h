#pragma once
#include <torch/extension.h>
#include <cstdio>
#include <tuple>
#include <string>

std::tuple<torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor>
fusedssim(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    bool train
);

torch::Tensor
fusedssim_backward(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    torch::Tensor &dL_dmap,
    torch::Tensor &dm_dmu1,
    torch::Tensor &dm_dsigma1_sq,
    torch::Tensor &dm_dsigma12
);


// fuse L1 & SSIM
// std::tuple<torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor>
torch::Tensor
fusedl1ssim(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    torch::Tensor &loss_map,
    torch::Tensor &dm_dmu1,
    torch::Tensor &dm_dsigma1_sq,
    torch::Tensor &dm_dsigma12,
    float l1_ratio
);

// torch::Tensor
void
fusedl1ssim_backward(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    torch::Tensor &dL_dmap,
    torch::Tensor &dm_dmu1,
    torch::Tensor &dm_dsigma1_sq,
    torch::Tensor &dm_dsigma12,
    torch::Tensor &dL_dimg1,
    float l1_ratio
);


// fuse RGB_L1 & SSIM & Depth_L1
void
fusedloss(
  float C1,
  float C2,
  torch::Tensor &img1,
  torch::Tensor &img2,
  // torch::Tensor &loss_map,
  torch::Tensor &dm_dmu1,
  torch::Tensor &dm_dsigma1_sq,
  torch::Tensor &dm_dsigma12
  // float l1_ratio
);

void
fusedloss_backward(
  float C1,
  float C2,
  torch::Tensor &img1,
  torch::Tensor &img2,
  torch::Tensor &invdepth1,
  torch::Tensor &invdepth2,
  torch::Tensor &dL_dmap,
  torch::Tensor &dm_dmu1,
  torch::Tensor &dm_dsigma1_sq,
  torch::Tensor &dm_dsigma12,
  torch::Tensor &dL_dimg1,
  torch::Tensor &dL_dinvdepth1,
  float l1_ratio,
  float depth_ratio
);