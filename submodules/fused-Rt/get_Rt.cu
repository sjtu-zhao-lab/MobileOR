#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// Forward computation: 6D rotation vector + translation vector → 4x4 w2c matrix
template <typename scalar_t>
__global__ void w2c_matrix_forward_kernel(
    const scalar_t* __restrict__ r,        // 6D rotation vector (3,2) → flattened to 6 elements
    const scalar_t* __restrict__ t,        // translation vector (3,)
    scalar_t* __restrict__ output          // 4x4 output matrix (4,4)
) {
    // Since batch_size=1, a single thread can handle this (no loop needed)
    // Step 1: Compute rotation matrix R (3x3)
    // Parse first 3 elements of 6D rotation vector (b1_initial)
    scalar_t b1ix = r[0], b1iy = r[2], b1iz = r[4];
    scalar_t norm_b1 = sqrtf(b1ix*b1ix + b1iy*b1iy + b1iz*b1iz + 1e-8f);
    scalar_t b1x = b1ix / norm_b1;
    scalar_t b1y = b1iy / norm_b1;
    scalar_t b1z = b1iz / norm_b1;

    // Parse last 3 elements of 6D rotation vector (b2_initial)
    scalar_t b2ix = r[1], b2iy = r[3], b2iz = r[5];
    scalar_t proj = b1x*b2ix + b1y*b2iy + b1z*b2iz;  // projection onto b1
    scalar_t b2ox = b2ix - proj * b1x;  // orthogonalize
    scalar_t b2oy = b2iy - proj * b1y;
    scalar_t b2oz = b2iz - proj * b1z;
    scalar_t norm_b2 = sqrtf(b2ox*b2ox + b2oy*b2oy + b2oz*b2oz + 1e-8f);
    scalar_t b2x = b2ox / norm_b2;
    scalar_t b2y = b2oy / norm_b2;
    scalar_t b2z = b2oz / norm_b2;

    // Compute b3 = cross(b1, b2)
    scalar_t b3x = b1y*b2z - b1z*b2y;
    scalar_t b3y = b1z*b2x - b1x*b2z;
    scalar_t b3z = b1x*b2y - b1y*b2x;

    // Step 2: Assemble 4x4 w2c matrix (row-major storage)
    // First row: [b1x, b2x, b3x, tx]
    output[0] = b1x;
    output[1] = b2x;
    output[2] = b3x;
    output[3] = t[0];  // tx

    // Second row: [b1y, b2y, b3y, ty]
    output[4] = b1y;
    output[5] = b2y;
    output[6] = b3y;
    output[7] = t[1];  // ty

    // Third row: [b1z, b2z, b3z, tz]
    output[8] = b1z;
    output[9] = b2z;
    output[10] = b3z;
    output[11] = t[2];  // tz

    // Fourth row: [0, 0, 0, 1]
    output[12] = 0.0f;
    output[13] = 0.0f;
    output[14] = 0.0f;
    output[15] = 1.0f;
}

template <typename scalar_t>
__global__ void w2c_matrix_backward_kernel(
    const scalar_t* __restrict__ r,             // 6D rotation vector (3,2) flattened [r00, r01, r10, r11, r20, r21]
    const scalar_t* __restrict__ t,             // translation vector (3,)
    const scalar_t* __restrict__ grad_output,   // gradient of 4x4 output matrix (row-major storage)
    scalar_t* __restrict__ grad_r,              // gradient of r (same shape as r)
    scalar_t* __restrict__ grad_t               // gradient of t (same shape as t)
) {
    // ---------------------------
    // Step 1: Restore intermediate variables from forward computation (rotation matrix related)
    // ---------------------------
    // Extract b1_initial (elements 0, 2, 4 of r: corresponding to (0,0), (1,0), (2,0))
    scalar_t b1ix = r[0], b1iy = r[2], b1iz = r[4];
    scalar_t norm_b1 = sqrtf(b1ix*b1ix + b1iy*b1iy + b1iz*b1iz + 1e-8f);
    scalar_t b1x = b1ix / norm_b1;  // normalized b1 (first column of rotation matrix)
    scalar_t b1y = b1iy / norm_b1;
    scalar_t b1z = b1iz / norm_b1;

    // Extract b2_initial (elements 1, 3, 5 of r: corresponding to (0,1), (1,1), (2,1))
    scalar_t b2ix = r[1], b2iy = r[3], b2iz = r[5];
    scalar_t proj = b1x*b2ix + b1y*b2iy + b1z*b2iz;  // projection of b2_initial onto b1
    scalar_t b2ox = b2ix - proj * b1x;  // orthogonalized b2
    scalar_t b2oy = b2iy - proj * b1y;
    scalar_t b2oz = b2iz - proj * b1z;
    scalar_t norm_b2 = sqrtf(b2ox*b2ox + b2oy*b2oy + b2oz*b2oz + 1e-8f);
    scalar_t b2x = b2ox / norm_b2;  // normalized b2 (second column of rotation matrix)
    scalar_t b2y = b2oy / norm_b2;
    scalar_t b2z = b2oz / norm_b2;

    // Compute b3 (third column of rotation matrix, obtained by cross product of b1 and b2)
    scalar_t b3x = b1y*b2z - b1z*b2y;
    scalar_t b3y = b1z*b2x - b1x*b2z;
    scalar_t b3z = b1x*b2y - b1y*b2x;

    // ---------------------------
    // Step 2: Parse output gradient (grad_output)
    // ---------------------------
    // grad_output is 4x4 row-major storage, first 3 rows correspond to gradients for rotation matrix R and translation t
    // Gradients for rotation matrix R (first 3 rows, first 3 columns)
    scalar_t g_R00 = grad_output[0];  // gradient for b1x (first row, first column)
    scalar_t g_R01 = grad_output[1];  // gradient for b2x (first row, second column)
    scalar_t g_R02 = grad_output[2];  // gradient for b3x (first row, third column)
    scalar_t g_R10 = grad_output[4];  // gradient for b1y (second row, first column)
    scalar_t g_R11 = grad_output[5];  // gradient for b2y (second row, second column)
    scalar_t g_R12 = grad_output[6];  // gradient for b3y (second row, third column)
    scalar_t g_R20 = grad_output[8];  // gradient for b1z (third row, first column)
    scalar_t g_R21 = grad_output[9];  // gradient for b2z (third row, second column)
    scalar_t g_R22 = grad_output[10]; // gradient for b3z (third row, third column)

    // Gradients for translation vector t (first 3 rows, fourth column)
    grad_t[0] = grad_output[3];   // gradient for tx
    grad_t[1] = grad_output[7];   // gradient for ty
    grad_t[2] = grad_output[11];  // gradient for tz

    // ---------------------------
    // Step 3: Compute gradient of rotation matrix R with respect to input r (chain rule)
    // ---------------------------
    // 3.1 Extract gradients for each column of R (b1, b2, b3 correspond to columns 0, 1, 2 of R)
    scalar_t g_b1x = g_R00, g_b1y = g_R10, g_b1z = g_R20;  // gradient for b1 (column 0)
    scalar_t g_b2x = g_R01, g_b2y = g_R11, g_b2z = g_R21;  // gradient for b2 (column 1)
    scalar_t g_b3x = g_R02, g_b3y = g_R12, g_b3z = g_R22;  // gradient for b3 (column 2)

    // 3.2 Backpropagate gradients from b3 to b1 and b2 (derivative of cross product)
    // Cross product derivative: ∂b3/∂b1 = -b2^× (skew-symmetric matrix), ∂b3/∂b2 = b1^×
    // Therefore: grad_b1 += cross(b2, grad_b3), grad_b2 += cross(grad_b3, b1)
    scalar_t cross_b2_gb3_x = b2y * g_b3z - b2z * g_b3y;
    scalar_t cross_b2_gb3_y = b2z * g_b3x - b2x * g_b3z;
    scalar_t cross_b2_gb3_z = b2x * g_b3y - b2y * g_b3x;
    g_b1x += cross_b2_gb3_x;
    g_b1y += cross_b2_gb3_y;
    g_b1z += cross_b2_gb3_z;

    scalar_t cross_gb3_b1_x = g_b3y * b1z - g_b3z * b1y;
    scalar_t cross_gb3_b1_y = g_b3z * b1x - g_b3x * b1z;
    scalar_t cross_gb3_b1_z = g_b3x * b1y - g_b3y * b1x;
    g_b2x += cross_gb3_b1_x;
    g_b2y += cross_gb3_b1_y;
    g_b2z += cross_gb3_b1_z;

    // 3.3 Backpropagate gradients from b2 to b2_initial and b1
    // b2 = b2_ortho / norm_b2, where b2_ortho = b2_initial - proj*b1
    scalar_t grad_norm_b2 = -(b2x * g_b2x + b2y * g_b2y + b2z * g_b2z);  // ∂loss/∂norm_b2
    scalar_t gn2_over_nb2_sq = grad_norm_b2 / (norm_b2 * norm_b2 + 1e-16f);  // prevent division by zero

    // ∂loss/∂b2_ortho
    scalar_t g_b2o_x = g_b2x / norm_b2 + b2ox * gn2_over_nb2_sq;
    scalar_t g_b2o_y = g_b2y / norm_b2 + b2oy * gn2_over_nb2_sq;
    scalar_t g_b2o_z = g_b2z / norm_b2 + b2oz * gn2_over_nb2_sq;

    // ∂loss/∂b2_initial (derivative of b2_ortho with respect to b2_initial is 1)
    scalar_t g_b2i_x = g_b2o_x;
    scalar_t g_b2i_y = g_b2o_y;
    scalar_t g_b2i_z = g_b2o_z;

    // ∂loss/∂b1 (derivative of b2_ortho with respect to b1 is -proj)
    g_b1x -= proj * g_b2o_x;
    g_b1y -= proj * g_b2o_y;
    g_b1z -= proj * g_b2o_z;

    // Effect of ∂loss/∂proj on b1 and b2_initial (proj = b1·b2_initial)
    scalar_t sum_gb2o_b1 = g_b2o_x * b1x + g_b2o_y * b1y + g_b2o_z * b1z;
    g_b1x -= b2ix * sum_gb2o_b1;  // derivative of b1 with respect to proj is b2_initial
    g_b1y -= b2iy * sum_gb2o_b1;
    g_b1z -= b2iz * sum_gb2o_b1;
    g_b2i_x -= b1x * sum_gb2o_b1;  // derivative of b2_initial with respect to proj is b1
    g_b2i_y -= b1y * sum_gb2o_b1;
    g_b2i_z -= b1z * sum_gb2o_b1;

    // 3.4 Backpropagate gradients from b1 to b1_initial
    // b1 = b1_initial / norm_b1
    scalar_t grad_norm_b1 = -(b1x * g_b1x + b1y * g_b1y + b1z * g_b1z);  // ∂loss/∂norm_b1
    scalar_t gn1_over_nb1_sq = grad_norm_b1 / (norm_b1 * norm_b1 + 1e-16f);  // prevent division by zero

    // ∂loss/∂b1_initial
    scalar_t g_b1i_x = g_b1x / norm_b1 + b1ix * gn1_over_nb1_sq;
    scalar_t g_b1i_y = g_b1y / norm_b1 + b1iy * gn1_over_nb1_sq;
    scalar_t g_b1i_z = g_b1z / norm_b1 + b1iz * gn1_over_nb1_sq;

    // ---------------------------
    // Step 4: Assemble gradient of r (fill according to r's storage format)
    // ---------------------------
    // r's storage format: [r00, r01, r10, r11, r20, r21]
    grad_r[0] = g_b1i_x;  // gradient for r00 (b1_initial.x)
    grad_r[1] = g_b2i_x;  // gradient for r01 (b2_initial.x)
    grad_r[2] = g_b1i_y;  // gradient for r10 (b1_initial.y)
    grad_r[3] = g_b2i_y;  // gradient for r11 (b2_initial.y)
    grad_r[4] = g_b1i_z;  // gradient for r20 (b1_initial.z)
    grad_r[5] = g_b2i_z;  // gradient for r21 (b2_initial.z)
}

// sixD2mtx computation: 6D rotation vector → 3x3 w2c matrix
template <typename scalar_t>
__global__ void sixD2mtx_forward_kernel(
    const scalar_t* __restrict__ r,        // 6D rotation vector (3,2) → flattened to 6 elements
    scalar_t* __restrict__ output          // 3x3 output matrix (3,3)
) {
    // Since batch_size=1, a single thread can handle this (no loop needed)
    // Step 1: Compute rotation matrix R (3x3)
    // Parse first 3 elements of 6D rotation vector (b1_initial)
    scalar_t b1ix = r[0], b1iy = r[2], b1iz = r[4];
    scalar_t norm_b1 = sqrtf(b1ix*b1ix + b1iy*b1iy + b1iz*b1iz + 1e-8f);
    scalar_t b1x = b1ix / norm_b1;
    scalar_t b1y = b1iy / norm_b1;
    scalar_t b1z = b1iz / norm_b1;

    // Parse last 3 elements of 6D rotation vector (b2_initial)
    scalar_t b2ix = r[1], b2iy = r[3], b2iz = r[5];
    scalar_t proj = b1x*b2ix + b1y*b2iy + b1z*b2iz;  // projection onto b1
    scalar_t b2ox = b2ix - proj * b1x;  // orthogonalize
    scalar_t b2oy = b2iy - proj * b1y;
    scalar_t b2oz = b2iz - proj * b1z;
    scalar_t norm_b2 = sqrtf(b2ox*b2ox + b2oy*b2oy + b2oz*b2oz + 1e-8f);
    scalar_t b2x = b2ox / norm_b2;
    scalar_t b2y = b2oy / norm_b2;
    scalar_t b2z = b2oz / norm_b2;

    // Compute b3 = cross(b1, b2)
    scalar_t b3x = b1y*b2z - b1z*b2y;
    scalar_t b3y = b1z*b2x - b1x*b2z;
    scalar_t b3z = b1x*b2y - b1y*b2x;

    // Step 2: Assemble 4x4 w2c matrix (row-major storage)
    // First row: [b1x, b2x, b3x, tx]
    output[0] = b1x;
    output[1] = b2x;
    output[2] = b3x;

    // Second row: [b1y, b2y, b3y, ty]
    output[3] = b1y;
    output[4] = b2y;
    output[5] = b3y;

    // Third row: [b1z, b2z, b3z, tz]
    output[6] = b1z;
    output[7] = b2z;
    output[8] = b3z;
}

// Forward computation entry point (CPU call)
torch::Tensor w2c_matrix_forward(torch::Tensor r, torch::Tensor t) {
    // Check input (batch_size=1, fixed shape)
    // TORCH_CHECK(r.shape() == torch::IntArrayRef({3, 2}), "r must be a CUDA tensor with shape (3,2)");
    // TORCH_CHECK(t.shape() == torch::IntArrayRef({3}), "t must be a CUDA tensor with shape (3,)");
    // TORCH_CHECK(r.device().is_cuda() && t.device().is_cuda(), "Inputs must be CUDA tensors");

    // Initialize 4x4 output matrix
    torch::Tensor output = torch::empty({4, 4}, r.options());

    // Call CUDA kernel (batch_size=1, single thread processing)
    AT_DISPATCH_FLOATING_TYPES(r.scalar_type(), "w2c_matrix_forward", ([&] {
        w2c_matrix_forward_kernel<scalar_t><<<1, 1>>>(  // 1 block, 1 thread
            r.contiguous().data_ptr<scalar_t>(),
            t.contiguous().data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>()
        );
    }));

    return output;
}

// Backward computation entry point
std::vector<torch::Tensor> w2c_matrix_backward(torch::Tensor r, torch::Tensor t, torch::Tensor grad_output) {
    // TORCH_CHECK(r.shape() == torch::IntArrayRef({3, 2}), "r shape error");
    // TORCH_CHECK(t.shape() == torch::IntArrayRef({3}), "t shape error");
    // TORCH_CHECK(grad_output.shape() == torch::IntArrayRef({4, 4}), "grad_output must be a (4,4) CUDA tensor");

    // Initialize gradient tensors
    torch::Tensor grad_r = torch::zeros({3, 2}, r.options());
    torch::Tensor grad_t = torch::zeros({3}, t.options());

    // Call backward kernel function
    AT_DISPATCH_FLOATING_TYPES(r.scalar_type(), "w2c_matrix_backward", ([&] {
        w2c_matrix_backward_kernel<scalar_t><<<1, 1>>>(
            r.contiguous().data_ptr<scalar_t>(),
            t.contiguous().data_ptr<scalar_t>(),
            grad_output.contiguous().data_ptr<scalar_t>(),
            grad_r.data_ptr<scalar_t>(),
            grad_t.data_ptr<scalar_t>()
        );
    }));

    return {grad_r, grad_t};  // Return gradients for r and t
}

// sixD2mtx computation entry point (CPU call)
torch::Tensor sixD2mtx_forward(torch::Tensor r) {
    // Check input (batch_size=1, fixed shape)
    // TORCH_CHECK(r.shape() == torch::IntArrayRef({3, 2}), "r must be a CUDA tensor with shape (3,2)");
    // TORCH_CHECK(t.shape() == torch::IntArrayRef({3}), "t must be a CUDA tensor with shape (3,)");
    // TORCH_CHECK(r.device().is_cuda() && t.device().is_cuda(), "Inputs must be CUDA tensors");

    // Initialize 3x3 output matrix
    torch::Tensor output = torch::empty({3, 3}, r.options());

    // Call CUDA kernel (batch_size=1, single thread processing)
    AT_DISPATCH_FLOATING_TYPES(r.scalar_type(), "sixD2mtx_forward", ([&] {
        sixD2mtx_forward_kernel<scalar_t><<<1, 1>>>(  // 1 block, 1 thread
            r.contiguous().data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>()
        );
    }));

    return output;
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &w2c_matrix_forward, "w2c matrix forward (CUDA)");
    m.def("backward", &w2c_matrix_backward, "w2c matrix backward (CUDA)");

    m.def("sixD2mtx_forward", &sixD2mtx_forward, "sixD2mtx forward (CUDA)");
}