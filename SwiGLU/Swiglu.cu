
#include <cstdio>
#include<cstdlib>
#include<cmath>
#include<vector>
#include<random>
#include<cuda_runtime.h>
#include<algorithm>
#include<cstdint>

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t err_ = (call);                                                    \
        if (err_ != cudaSuccess) {                                                    \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_),     \
                    __FILE__, __LINE__);                                              \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

__device__ float silu(float x)
{
    return x / (1.0f + expf(-x));
}

__global__ void swiglu_kernel(
    const float * __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ Y,
    int N
)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x; //calculating threadID
    int stride = gridDim.x * blockDim.x;

    // grid-stride: thread tid covers group tid*4, then jumps by the whole
    // grid's width and covers another group -- correct for ANY grid size,
    // not just one sized to exactly cover N.
    for (int i = tid * 4; i < N; i += stride * 4) {
        if(i+3 < N){ //Checking if 4 elements are available
            //Vectorised loads
            float4 a = *reinterpret_cast<const float4*>(&A[i]);
            float4 b = *reinterpret_cast<const float4*>(&B[i]);

            //Calculate SwiGLU
            float4 y;
            y.x = a.x * silu(b.x);
            y.y = a.y * silu(b.y);
            y.z = a.z * silu(b.z);
            y.w = a.w * silu(b.w);

            //vectorized store
            *reinterpret_cast<float4*>(&Y[i]) = y;
        }
        else{
            //handle remaining elements
            for (int j = i ; j<N ;j++){
                Y[j] = A[j]*silu(B[j]);
            }
        }
    }
}

__global__ void swiglu_kernel_scalar(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ Y, int N){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < N; i += stride) {
        Y[i] = A[i] * silu(B[i]);
    }
}

static bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 0xF) == 0;
}

cudaError_t launch_swiglu(
    const float* A,
    const float* B,
    float* Y,
    int N
){
    if (N <= 0) return cudaSuccess;

    // float4 reinterpret_cast is only well-defined on 16-byte-aligned
    // pointers -- fall back to the always-safe scalar kernel otherwise.
    if (!(is_aligned16(A) && is_aligned16(B) && is_aligned16(Y))) {
        int min_grid, threads;
        cudaOccupancyMaxPotentialBlockSize(&min_grid, &threads, swiglu_kernel_scalar, 0, 0);
        int blocks = std::max(1, std::min(min_grid, (N + threads - 1) / threads));
        swiglu_kernel_scalar<<<blocks, threads>>>(A, B, Y, N);
        return cudaGetLastError();
    }

    int n_groups = (N + 3) / 4;
    int min_grid, threads;
    cudaOccupancyMaxPotentialBlockSize(&min_grid, &threads, swiglu_kernel, 0, 0);
    int blocks = std::max(1, std::min(min_grid, (n_groups + threads - 1) / threads));

    swiglu_kernel<<<blocks,threads>>>(A,B,Y,N);
    return cudaGetLastError();
}

int main()
{
    int N = 4096;

    // 1. Allocate CPU memory
    std::vector<float> h_A(N);
    std::vector<float> h_B(N);
    std::vector<float> h_Y(N);

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    for (int i = 0; i < N; i++)
    {
        h_A[i] = dist(gen);
        h_B[i] = dist(gen);
    }

    // 2. Allocate GPU memory
    float *d_A, *d_B, *d_Y;

    CUDA_CHECK(cudaMalloc(&d_A, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y, N * sizeof(float)));

    // 3. Copy inputs to GPU
    CUDA_CHECK(cudaMemcpy(
        d_A, h_A.data(), N * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_B, h_B.data(), N * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    // 4. Launch kernel
    CUDA_CHECK(launch_swiglu(d_A, d_B, d_Y, N));

    // 5. Wait for GPU execution
    CUDA_CHECK(cudaDeviceSynchronize());

    // 6. Copy result back to CPU
    CUDA_CHECK(cudaMemcpy(
        h_Y.data(), d_Y, N * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    float max_error = 0.0f;

    for (int i = 0; i < N; i++)
    {
        float expected =
            h_A[i] * (h_B[i] / (1.0f + std::exp(-h_B[i])));

        float error = std::abs(h_Y[i] - expected);

        max_error = std::max(max_error, error);
    }

    printf("Maximum error: %e\n", max_error);

    if (max_error < 1e-5f)
        printf("SwiGLU validation PASSED\n");
    else
        printf("SwiGLU validation FAILED\n");

    // 7. Free GPU memory
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_Y));

    return 0;
}
