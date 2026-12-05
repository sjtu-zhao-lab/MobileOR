from typing import NamedTuple
import torch.nn as nn
import torch
from fused_loss_cuda import fusedssim, fusedssim_backward
from fused_loss_cuda import fusedl1ssim, fusedl1ssim_backward
from fused_loss_cuda import fusedloss, fusedloss_backward
from fused_loss_cuda import fusedmaskedloss, fusedmaskedloss_backward

allowed_padding = ["same", "valid"]

class FusedSSIMMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, C1, C2, img1, img2, padding="same", train=True):
        ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = fusedssim(C1, C2, img1, img2, train)

        if padding == "valid":
            ssim_map = ssim_map[:, :, 5:-5, 5:-5]

        ctx.save_for_backward(img1.detach(), img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
        ctx.C1 = C1
        ctx.C2 = C2
        ctx.padding = padding

        return ssim_map

    @staticmethod
    def backward(ctx, opt_grad):
        img1, img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = ctx.saved_tensors
        C1, C2, padding = ctx.C1, ctx.C2, ctx.padding
        dL_dmap = opt_grad
        if padding == "valid":
            dL_dmap = torch.zeros_like(img1)
            dL_dmap[:, :, 5:-5, 5:-5] = opt_grad
        grad = fusedssim_backward(C1, C2, img1, img2, dL_dmap, dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
        return None, None, grad, None, None, None

def fused_ssim(img1, img2, padding="same", train=True):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    assert padding in allowed_padding

    map = FusedSSIMMap.apply(C1, C2, img1, img2, padding, train)
    return map.mean()


# fuse L1 & SSIM
class FusedL1SSIMMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, C1, C2, img1, img2, padding="same", train=True, l1_ratio=0.8):
        ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = fusedl1ssim(C1, C2, img1, img2, train, l1_ratio)

        if padding == "valid":
            ssim_map = ssim_map[:, :, 5:-5, 5:-5]

        ctx.save_for_backward(img1.detach(), img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
        ctx.C1 = C1
        ctx.C2 = C2
        ctx.padding = padding
        ctx.l1_ratio = l1_ratio

        return ssim_map

    @staticmethod
    def backward(ctx, opt_grad):
        img1, img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = ctx.saved_tensors
        C1, C2, padding, l1_ratio = ctx.C1, ctx.C2, ctx.padding, ctx.l1_ratio
        dL_dmap = opt_grad
        if padding == "valid":
            dL_dmap = torch.zeros_like(img1)
            dL_dmap[:, :, 5:-5, 5:-5] = opt_grad
        grad = fusedl1ssim_backward(C1, C2, img1, img2, dL_dmap, dm_dmu1, dm_dsigma1_sq, dm_dsigma12, l1_ratio)
        return None, None, grad, None, None, None, None

def fused_l1_ssim(img1, img2, padding="same", train=True, l1_ratio=0.8):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    assert padding in allowed_padding

    map = FusedL1SSIMMap.apply(C1, C2, img1, img2, padding, train, l1_ratio)
    # return map.mean()
    return map


# fuse RGB_L1 & SSIM & Depth_L1
class FusedLossMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, C1, C2, img1, img2, invdepth1, invdepth2, padding="same", train=True, l1_ratio=0.8, depth_ratio=1e-2):
        loss_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = fusedloss(C1, C2, img1, img2, invdepth1, invdepth2, train, l1_ratio, depth_ratio)

        if padding == "valid":
            loss_map = loss_map[:, :, 5:-5, 5:-5]

        ctx.save_for_backward(img1.detach(), img2, invdepth1.detach(), invdepth2.detach(), dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
        ctx.C1 = C1
        ctx.C2 = C2
        ctx.padding = padding
        ctx.l1_ratio = l1_ratio
        ctx.depth_ratio = depth_ratio

        return loss_map

    @staticmethod
    def backward(ctx, opt_grad):
        img1, img2, invdepth1, invdepth2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = ctx.saved_tensors
        C1, C2, padding, l1_ratio, depth_ratio = ctx.C1, ctx.C2, ctx.padding, ctx.l1_ratio, ctx.depth_ratio
        dL_dmap = opt_grad
        if padding == "valid":
            dL_dmap = torch.zeros_like(img1)
            dL_dmap[:, :, 5:-5, 5:-5] = opt_grad
        grad_img1, grad_invdepth1, grad_invdepth2 = fusedloss_backward(C1, C2, img1, img2, invdepth1, invdepth2, dL_dmap, dm_dmu1, dm_dsigma1_sq, dm_dsigma12, l1_ratio, depth_ratio)
        return None, None, grad_img1, None, grad_invdepth1, grad_invdepth2, None, None, None, None

def fused_loss(img1, img2, invdepth1, invdepth2, padding="same", train=True, l1_ratio=0.8, depth_ratio=1e-2):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    assert padding in allowed_padding

    map = FusedLossMap.apply(C1, C2, img1, img2, invdepth1, invdepth2, padding, train, l1_ratio, depth_ratio)
    # return map.mean()
    return map


# with tile mask
class FusedMaskedLossMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, C1, C2, img1, img2, invdepth1, invdepth2, tile_mask, padding="same", train=True, l1_ratio=0.8, depth_ratio=1e-2):
        loss_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = fusedmaskedloss(C1, C2, img1, img2, invdepth1, invdepth2, tile_mask, train, l1_ratio, depth_ratio)

        # if padding == "valid":
        #     loss_map = loss_map[:, :, 5:-5, 5:-5]

        ctx.save_for_backward(img1.detach(), img2, invdepth1.detach(), invdepth2.detach(), tile_mask.detach(), dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
        ctx.C1 = C1
        ctx.C2 = C2
        ctx.padding = padding
        ctx.l1_ratio = l1_ratio
        ctx.depth_ratio = depth_ratio

        return loss_map

    @staticmethod
    def backward(ctx, gradient=None):
        img1, img2, invdepth1, invdepth2, tile_mask, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = ctx.saved_tensors
        C1, C2, padding, l1_ratio, depth_ratio = ctx.C1, ctx.C2, ctx.padding, ctx.l1_ratio, ctx.depth_ratio
        # dL_dmap = opt_grad
        # if padding == "valid":
        #     dL_dmap = torch.zeros_like(img1)
        #     dL_dmap[:, :, 5:-5, 5:-5] = opt_grad
        grad_img1, grad_invdepth1, grad_invdepth2 = fusedmaskedloss_backward(C1, C2, img1, img2, invdepth1, invdepth2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12, tile_mask, l1_ratio, depth_ratio)
        return None, None, grad_img1, None, grad_invdepth1, grad_invdepth2, None, None, None, None, None

def fused_masked_loss(img1, img2, invdepth1, invdepth2, tile_mask, padding="same", train=True, l1_ratio=0.8, depth_ratio=1e-2):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    assert padding in allowed_padding
    if tile_mask.shape[0] != 0:
        H, W = img1.shape[2], img1.shape[3]
        assert (H + 15) // 16 == tile_mask.shape[0] and (W + 15) // 16 == tile_mask.shape[1], "shape of tile_mask mismatch with images"

    map = FusedMaskedLossMap.apply(C1, C2, img1, img2, invdepth1, invdepth2, tile_mask, padding, train, l1_ratio, depth_ratio)
    # return map.mean()
    return map