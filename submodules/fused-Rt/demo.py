import torch
import numpy as np
from torch.autograd import Function

class SixD2MtxFunction(Function):
    @staticmethod
    def forward(ctx, r):
        """
        Forward pass: consistent with the original sixD2mtx
        Args:
            r: Input 6D rotation representation, shape (..., 3, 2) or (..., 6) (adjust based on actual input)
               Assume r has shape (..., 3, 2), where r[..., :, 0] = b1_initial, r[..., :, 1] = b2_initial
        Returns:
            Orthogonal rotation matrix, shape (..., 3, 3)
        """
        # Step 1: Compute b1 (normalize first column of r)
        b1_initial = r[..., 0]  # shape (..., 3)
        norm_b1 = torch.norm(b1_initial, dim=-1, keepdim=True)  # (..., 1)
        b1 = b1_initial / norm_b1  # normalize

        # Step 2: Compute b2 (orthogonalize and normalize)
        b2_initial = r[..., 1]  # (..., 3)
        proj = torch.sum(b1 * b2_initial, dim=-1, keepdim=True)  # projection of b2_initial onto b1 (..., 1)
        b2_ortho = b2_initial - proj * b1  # orthogonalize (..., 3)
        norm_b2 = torch.norm(b2_ortho, dim=-1, keepdim=True)  # (..., 1)
        b2 = b2_ortho / norm_b2  # normalize

        # Step 3: Compute b3 (cross product of b1 and b2)
        b3 = torch.cross(b1, b2, dim=-1)  # (..., 3)

        # Stack results into 3x3 matrix
        output = torch.stack([b1, b2, b3], dim=-1)  # (..., 3, 3)

        # Save intermediate variables for backward pass
        ctx.save_for_backward(r, b1_initial, norm_b1, b1, b2_initial, proj, b2_ortho, norm_b2, b2, b3)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass: manually compute gradient ∂loss/∂r = ∂loss/∂output · ∂output/∂r
        Args:
            grad_output: Gradient of output matrix, shape matching forward output (..., 3, 3)
        Returns:
            Gradient of r, shape matching input r (..., 3, 2)
        """
        # Restore intermediate variables from forward pass
        r, b1_initial, norm_b1, b1, b2_initial, proj, b2_ortho, norm_b2, b2, b3 = ctx.saved_tensors
        grad_r = torch.zeros_like(r)  # Initialize gradient of r

        # ---------------------------
        # 1. Parse grad_output into gradients for b1, b2, b3
        # ---------------------------
        grad_b1 = grad_output[..., :, 0].clone()  # Gradient of output w.r.t b1 (..., 3)
        grad_b2 = grad_output[..., :, 1].clone()  # Gradient of output w.r.t b2 (..., 3)
        grad_b3 = grad_output[..., :, 2].clone()  # Gradient of output w.r.t b3 (..., 3)

        # ---------------------------
        # 2. Compute gradients of b3 w.r.t b1 and b2, backpropagate to b1 and b2
        #    b3 = cross(b1, b2) → ∂b3/∂b1 = -b2^×, ∂b3/∂b2 = b1^× (skew-symmetric matrices)
        # ---------------------------
        # Multiplication with skew-symmetric matrix is equivalent to cross product
        grad_b1 += torch.cross(b2, grad_b3, dim=-1)  # ∂loss/∂b1 += ∂loss/∂b3 · ∂b3/∂b1
        grad_b2 += torch.cross(grad_b3, b1, dim=-1)  # ∂loss/∂b2 += ∂loss/∂b3 · ∂b3/∂b2

        # ---------------------------
        # 3. Compute gradients of b2 w.r.t b2_initial and b1, backpropagate to b2_initial and b1
        #    b2 = b2_ortho / norm_b2, where b2_ortho = b2_initial - proj*b1, proj = b1·b2_initial
        # ---------------------------
        # 3.1 Gradient of b2 w.r.t norm_b2 → backpropagate to b2_ortho
        grad_norm_b2 = torch.sum(-b2 * grad_b2, dim=-1, keepdim=True)  # (..., 1)
        # 3.2 Gradient of b2 w.r.t b2_ortho → backpropagate to b2_ortho and proj
        grad_b2_ortho = (grad_b2 / norm_b2) + (b2_ortho * grad_norm_b2) / (norm_b2 ** 2)  # (..., 3)
        # 3.3 Gradient of b2_ortho w.r.t b2_initial and b1 → backpropagate to b2_initial and b1
        grad_b2_initial = grad_b2_ortho  # ∂b2_ortho/∂b2_initial = I (identity matrix)
        grad_b1 += -proj * grad_b2_ortho  # ∂b2_ortho/∂b1 = -proj (scalar multiplication)
        # 3.4 Gradient of proj w.r.t b1 and b2_initial → backpropagate to b1 and b2_initial
        grad_b1 += -(b2_initial * torch.sum(grad_b2_ortho * b1, dim=-1, keepdim=True))  # (..., 3)
        # grad_b2_initial += (b1 * torch.sum(grad_b2_ortho * b1, dim=-1, keepdim=True))  # (..., 3)
        grad_b2_initial -= (b1 * torch.sum(grad_b2_ortho * b1, dim=-1, keepdim=True))  # (..., 3)

        # ---------------------------
        # 4. Compute gradients of b1 w.r.t b1_initial, backpropagate to b1_initial
        #    b1 = b1_initial / norm_b1
        # ---------------------------
        # 4.1 Gradient of b1 w.r.t norm_b1 → backpropagate to b1_initial
        grad_norm_b1 = torch.sum(-b1 * grad_b1, dim=-1, keepdim=True)  # (..., 1)
        # 4.2 Gradient of b1 w.r.t b1_initial → backpropagate to b1_initial
        grad_b1_initial = (grad_b1 / norm_b1) + (b1_initial * grad_norm_b1) / (norm_b1 **2)  # (..., 3)

        # ---------------------------
        # 5. Assemble gradient of r (column 0 of r corresponds to b1_initial, column 1 to b2_initial)
        # ---------------------------
        grad_r[..., 0] = grad_b1_initial  # Gradient of r[...,0]
        grad_r[..., 1] = grad_b2_initial  # Gradient of r[...,1]

        return grad_r


# Wrap as callable function
def sixD2mtx(r):
    return SixD2MtxFunction.apply(r)

# ---------------------------
# 1. Original PyTorch implementation (forward + backward)
# ---------------------------
def sixD2mtx_pytorch(r):
    """Original PyTorch implementation: 6D to 3x3 rotation matrix"""
    b1 = r[..., 0].clone()
    b1 = b1 / torch.norm(b1, dim=-1, keepdim=True)
    b2 = r[..., 1].clone() - torch.sum(b1 * r[..., 1].clone(), dim=-1, keepdim=True) * b1
    b2 = b2 / torch.norm(b2, dim=-1, keepdim=True)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)  # shape (3,3)

def get_w2c_pytorch(r, t):
    """Original PyTorch implementation: generate 4x4 w2c matrix"""
    R = sixD2mtx_pytorch(r)  # (3,3)
    w2c = torch.eye(4, device=r.device, dtype=r.dtype)
    w2c[:3, :3] = R  # rotation part
    w2c[:3, 3] = t   # translation part
    return w2c  # (4,4)

# ---------------------------
# 2. CUDA custom operator implementation (import previous interface)
# ---------------------------
from fused_Rt import fused_get_Rt  # custom CUDA operator

# ---------------------------
# 3. Verify forward pass consistency
# ---------------------------
def test_forward_consistency():
    # Generate random input (batch_size=1, CUDA tensor)
    r = torch.randn(3, 2, device="cuda", dtype=torch.float32, requires_grad=True)
    t = torch.randn(3, device="cuda", dtype=torch.float32, requires_grad=True)

    # Original PyTorch computation
    w2c_pytorch = get_w2c_pytorch(r, t)
    # print("w2c_pytorch:\n", w2c_pytorch)

    # Pytorch explicit backprop
    w2c_pytorch_1 = sixD2mtx(r)
    # print("w2c_pytorch_1:\n", w2c_pytorch_1)

    # CUDA operator computation
    w2c_cuda = fused_get_Rt(r, t)
    # print("w2c_cuda:\n", w2c_cuda)

    # Compare results (allow error within 1e-5)
    forward_error = torch.norm(w2c_pytorch - w2c_cuda).item()
    print(f"Forward pass error: {forward_error:.6e}")
    assert forward_error < 1e-5, "Forward pass results inconsistent!"

# ---------------------------
# 4. Verify backward pass consistency
# ---------------------------
def test_backward_consistency():
    # Generate random input
    r = torch.randn(3, 2, device="cuda", dtype=torch.float32, requires_grad=True)
    t = torch.randn(3, device="cuda", dtype=torch.float32, requires_grad=True)
    # r1 = r.clone().detach().requires_grad_(True)  # input for CUDA operator (independent variable)
    r2 = r.clone().detach().requires_grad_(True)  # input for CUDA operator (independent variable)
    t2 = t.clone().detach().requires_grad_(True)

    # Original PyTorch backward pass
    w2c_pytorch = get_w2c_pytorch(r, t)
    loss_pytorch = w2c_pytorch.sum()
    loss_pytorch.backward()
    grad_r_pytorch = r.grad.clone()
    grad_t_pytorch = t.grad.clone()
    # print("grad_r_pytorch:\n", grad_r_pytorch)

    # Zero gradients
    r.grad.zero_()
    t.grad.zero_()

    # CUDA operator backward pass
    w2c_cuda = fused_get_Rt(r2, t2)
    loss_cuda = w2c_cuda.sum()
    loss_cuda.backward()
    grad_r_cuda = r2.grad.clone()
    grad_t_cuda = t2.grad.clone()
    # print("grad_r_cuda:\n", grad_r_cuda)

    # Compare gradients (allow error within 1e-5)
    grad_r_error = torch.norm(grad_r_pytorch - grad_r_cuda).item()
    grad_t_error = torch.norm(grad_t_pytorch - grad_t_cuda).item()
    print(f"Gradient error for r: {grad_r_error:.6e}")
    print(f"Gradient error for t: {grad_t_error:.6e}")
    assert grad_r_error < 1e-5 and grad_t_error < 1e-5, "Backward pass gradients inconsistent!"

# ---------------------------
# 5. Execute verification
# ---------------------------
if __name__ == "__main__":
    print("Verifying forward pass...")
    test_forward_consistency()
    print("Verifying backward pass...")
    test_backward_consistency()
    print("All verifications passed! Forward/backward passes consistent between both methods.")