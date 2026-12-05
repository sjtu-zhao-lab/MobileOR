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
std::tuple<torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor>
fusedl1ssim(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    bool train,
    float l1_ratio
);

torch::Tensor
fusedl1ssim_backward(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    torch::Tensor &dL_dmap,
    torch::Tensor &dm_dmu1,
    torch::Tensor &dm_dsigma1_sq,
    torch::Tensor &dm_dsigma12,
    float l1_ratio
);


// fuse RGB_L1 & SSIM & Depth_L1
std::tuple<torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor>
fusedloss(
  float C1,
  float C2,
  torch::Tensor &img1,
  torch::Tensor &img2,
  torch::Tensor &invdepth1,
  torch::Tensor &invdepth2,
  bool train,
  float l1_ratio,
  float depth_ratio
);

std::tuple<torch::Tensor,torch::Tensor,torch::Tensor>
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
  float l1_ratio,
  float depth_ratio
);