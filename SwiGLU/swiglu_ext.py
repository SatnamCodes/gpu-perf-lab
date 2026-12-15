# swiglu_ext.py
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__global__ void swiglu_kernel(const float* __restrict__ A, const float* __restrict__ B,
                               float* __restrict__ Y, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid * 4; i < N; i += stride * 4) {
        if (i + 3 < N) {
            float4 a = *reinterpret_cast<const float4*>(&A[i]);
            float4 b = *reinterpret_cast<const float4*>(&B[i]);
            float4 y;
            y.x = a.x * silu(b.x); y.y = a.y * silu(b.y);
            y.z = a.z * silu(b.z); y.w = a.w * silu(b.w);
            *reinterpret_cast<float4*>(&Y[i]) = y;
        } else {
            for (int j = i; j < N; j++) Y[j] = A[j] * silu(B[j]);
        }
    }
}

// This is the function PyTorch calls. Tensor plumbing (shape checks, dtype,
// contiguity, grabbing raw pointers) lives here -- the kernel above stays
// framework-agnostic, same as your standalone .cu file.
torch::Tensor swiglu_forward(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.dtype() == torch::kFloat32, "this version is fp32 only");
    TORCH_CHECK(a.sizes() == b.sizes(), "shape mismatch");

    a = a.contiguous();
    b = b.contiguous();
    auto y = torch::empty_like(a);
    int N = a.numel();
    if (N == 0) return y;

    int threads = 256;
    int n_groups = (N + 3) / 4;
    int blocks = (n_groups + threads - 1) / threads;

    swiglu_kernel<<<blocks, threads>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>(), N);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "kernel launch failed: ", cudaGetErrorString(err));
    return y;
}
"""

cpp_src = "torch::Tensor swiglu_forward(torch::Tensor a, torch::Tensor b);"

_ext = load_inline(
    name="swiglu_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["swiglu_forward"],
    verbose=True,
)

swiglu_forward = _ext.swiglu_forward