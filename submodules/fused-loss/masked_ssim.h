#pragma once
#include <torch/extension.h>
#include <cstdio>
#include <tuple>
#include <string>

std::tuple<torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor>
// std::tuple<torch::Tensor,torch::Tensor,torch::Tensor>
fusedmaskedloss(
  float C1,
  float C2,
  torch::Tensor &img1,
  torch::Tensor &img2,
  torch::Tensor &invdepth1,
  torch::Tensor &invdepth2,
  torch::Tensor &tile_mask,
  bool train,
  float l1_ratio,
  float depth_ratio
);

std::tuple<torch::Tensor,torch::Tensor,torch::Tensor>
fusedmaskedloss_backward(
  float C1,
  float C2,
  torch::Tensor &img1,
  torch::Tensor &img2,
  torch::Tensor &invdepth1,
  torch::Tensor &invdepth2,
  // torch::Tensor &dL_dmap,
  torch::Tensor &dm_dmu1,
  torch::Tensor &dm_dsigma1_sq,
  torch::Tensor &dm_dsigma12,
  torch::Tensor &tile_mask,
  float l1_ratio,
  float depth_ratio
);