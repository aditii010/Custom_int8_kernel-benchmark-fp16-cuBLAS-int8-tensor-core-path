// int8_gemm_v2.cu
//
// Rung 2 of the optimization ladder. Same tiled structure as v1, but fixes
// the two biggest problems v1's benchmark exposed:
//
//   1. Scalar arithmetic -> __dp4a. __dp4a(a, b, c) packs 4 int8 values
//      into each of a and b (as a single int32) and does all 4
//      multiply-adds against accumulator c in one hardware instruction.
//      T4 (sm_75) has native support for this.
//
//   2. Uncoalesced single-byte loads -> vectorized int32 loads. Each thread
//      now reads a 4-byte-aligned int32 (4 packed int8s) per shared-memory
//      fill instead of 1 byte. A warp's worth of these loads is a
//      contiguous 128-byte transaction instead of 32 scattered 1-byte ones.
//
// Requirement: K must be divisible by 4 (checked host-side). This holds
// for every real transformer hidden/intermediate dimension we care about
// here (Llama-3-8B's are 4096 / 14336, both multiples of 4).
//
// Still NOT using tensor cores (mma.sync / cuBLASLt INT8 IMMA path) --
// that's the next rung, not this one. This kernel's job is to isolate how
// much of the v1 -> cuBLAS gap was "no vectorization" vs "no tensor cores".

#include <torch/extension.h>
#include <cuda_runtime.h>

#define TILE 16

__global__ void int8_gemm_v2_kernel(
    const int32_t* __restrict__ X4,   // [M, K/4], each int32 = 4 packed int8
    const int32_t* __restrict__ W4,   // [N, K/4]
    const float* __restrict__ w_scale,   // [N]
    float x_scale,
    float* __restrict__ Y,          // [M, N]
    int M, int N, int K4)
{
    __shared__ int32_t X_tile[TILE][TILE];
    __shared__ int32_t W_tile[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;   // index into M
    int col = blockIdx.x * TILE + threadIdx.x;   // index into N

    int32_t acc = 0;

    for (int t = 0; t < (K4 + TILE - 1) / TILE; ++t) {
        int k4 = t * TILE + threadIdx.x;

        // Coalesced: consecutive threadIdx.x -> consecutive int32 words.
        X_tile[threadIdx.y][threadIdx.x] =
            (row < M && k4 < K4) ? X4[row * K4 + k4] : 0;
        W_tile[threadIdx.y][threadIdx.x] =
            (col < N && k4 < K4) ? W4[col * K4 + (t * TILE + threadIdx.y)] : 0;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            // Each call does 4 multiply-adds (one packed int32 = 4 int8s) in one instruction.
            acc = __dp4a(X_tile[threadIdx.y][k], W_tile[k][threadIdx.x], acc);
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        Y[row * N + col] = static_cast<float>(acc) * x_scale * w_scale[col];
    }
}

torch::Tensor int8_gemm_v2(
    torch::Tensor X,        // [M, K] int8
    torch::Tensor W,        // [N, K] int8
    torch::Tensor w_scale,  // [N] float32
    torch::Tensor x_scale)  // scalar float32
{
    TORCH_CHECK(X.is_cuda() && W.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(X.dtype() == torch::kInt8 && W.dtype() == torch::kInt8, "X, W must be int8");
    TORCH_CHECK(X.is_contiguous() && W.is_contiguous(), "X, W must be contiguous");
    TORCH_CHECK(X.size(1) == W.size(1), "K dimension mismatch");
    TORCH_CHECK(X.size(1) % 4 == 0, "K must be divisible by 4 for dp4a packing");

    int M = X.size(0);
    int K = X.size(1);
    int N = W.size(0);
    int K4 = K / 4;

    auto Y = torch::empty({M, N}, X.options().dtype(torch::kFloat32));

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    int8_gemm_v2_kernel<<<grid, block>>>(
        reinterpret_cast<const int32_t*>(X.data_ptr<int8_t>()),
        reinterpret_cast<const int32_t*>(W.data_ptr<int8_t>()),
        w_scale.data_ptr<float>(),
        x_scale.item<float>(),
        Y.data_ptr<float>(),
        M, N, K4);

    return Y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int8_gemm_v2", &int8_gemm_v2, "dp4a-vectorized tiled INT8 GEMM (v2)");
}
