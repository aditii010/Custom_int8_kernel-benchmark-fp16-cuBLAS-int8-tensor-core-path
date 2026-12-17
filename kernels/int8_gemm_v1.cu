// int8_gemm_v1.cu
//
// Rung 1 of the optimization ladder: a correct, deliberately naive tiled
// INT8 GEMM. One int8 x int8 -> int32 multiply-add at a time, scalar,
// single-byte shared-memory loads. No dp4a, no tensor cores, no
// vectorization. This is the baseline every later rung is measured against
// -- it exists to make the *cost* of skipping hardware INT8 paths visible
// as a number, not to be fast.
//
// Y[M, N] = X[M, K] @ W[N, K]^T   (W stored PyTorch-Linear-style: [out, in])
// acc[m, n] = sum_k X[m, k] * W[n, k]           (int32 accumulation)
// Y[m, n]   = acc[m, n] * x_scale * w_scale[n]  (single dequant, at the end)

#include <torch/extension.h>
#include <cuda_runtime.h>

#define TILE 16

__global__ void int8_gemm_v1_kernel(
    const int8_t* __restrict__ X,   // [M, K]
    const int8_t* __restrict__ W,   // [N, K]
    const float* __restrict__ w_scale,   // [N]
    float x_scale,
    float* __restrict__ Y,          // [M, N]
    int M, int N, int K)
{
    __shared__ int8_t X_tile[TILE][TILE];
    __shared__ int8_t W_tile[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;   // index into M
    int col = blockIdx.x * TILE + threadIdx.x;   // index into N

    int32_t acc = 0;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int k_x = t * TILE + threadIdx.x;
        int k_w = t * TILE + threadIdx.x;

        X_tile[threadIdx.y][threadIdx.x] =
            (row < M && k_x < K) ? X[row * K + k_x] : 0;
        // W is [N, K]; each thread loads one element of the row `col`
        W_tile[threadIdx.y][threadIdx.x] =
            (col < N && k_w < K) ? W[col * K + (t * TILE + threadIdx.y)] : 0;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += static_cast<int32_t>(X_tile[threadIdx.y][k]) *
                   static_cast<int32_t>(W_tile[k][threadIdx.x]);
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        Y[row * N + col] = static_cast<float>(acc) * x_scale * w_scale[col];
    }
}

torch::Tensor int8_gemm_v1(
    torch::Tensor X,        // [M, K] int8
    torch::Tensor W,        // [N, K] int8
    torch::Tensor w_scale,  // [N] float32
    torch::Tensor x_scale)  // scalar float32
{
    TORCH_CHECK(X.is_cuda() && W.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(X.dtype() == torch::kInt8 && W.dtype() == torch::kInt8, "X, W must be int8");
    TORCH_CHECK(X.size(1) == W.size(1), "K dimension mismatch");

    int M = X.size(0);
    int K = X.size(1);
    int N = W.size(0);

    auto Y = torch::empty({M, N}, X.options().dtype(torch::kFloat32));

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    int8_gemm_v1_kernel<<<grid, block>>>(
        X.data_ptr<int8_t>(),
        W.data_ptr<int8_t>(),
        w_scale.data_ptr<float>(),
        x_scale.item<float>(),
        Y.data_ptr<float>(),
        M, N, K);

    return Y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int8_gemm_v1", &int8_gemm_v1, "Naive tiled INT8 GEMM (v1)");
}
