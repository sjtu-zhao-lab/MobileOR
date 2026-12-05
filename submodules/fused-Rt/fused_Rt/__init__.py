import torch
from torch.autograd import Function
import fused_Rt_cuda

class getRtCUDA(Function):
    @staticmethod
    def forward(ctx, r, t):
        # Save input for backward pass
        ctx.save_for_backward(r, t)
        # Call CUDA forward function
        output = fused_Rt_cuda.forward(r, t)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        r, t = ctx.saved_tensors
        # Call CUDA backward function, return gradients for r and t
        grad_r, grad_t = fused_Rt_cuda.backward(r, t, grad_output)
        return grad_r, grad_t

# Wrap as easy-to-use function
def fused_get_Rt(r, t):
    """
    Generate 4x4 w2c matrix from 6D rotation vector r and translation vector t (batch_size=1)
    Args:
        r: CUDA tensor of shape (3,2) (6D rotation representation)
        t: CUDA tensor of shape (3,) (translation vector)
    Returns:
        4x4 w2c matrix of shape (4,4)
    """
    return getRtCUDA.apply(r, t)

def fused_get_R(r):
    return fused_Rt_cuda.sixD2mtx_forward(r)