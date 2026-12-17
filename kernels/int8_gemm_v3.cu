// int8_gemm_v3.cu
//
// Rung 3 of the optimization ladder: real Turing tensor cores, via CUDA's
// documented nvcuda::wmma C++ API (not cuBLASLt, not raw mma.sync PTX --
// this is the standard way NVIDIA's own INT8 tensor-core samples do it).
//
// v1 -> v2 fixed scalar arithmetic and uncoalesced loads (4.5-5x speedup),
// but was still 2-3x slower than cuBLAS because dp4a is a CUDA-core
// instruction, not a tensor-core one. This kernel routes the actual
// multiply-accumulate through the tensor cores to close that gap.
//
// The catch, and it's a real one: wmma operates on fixed 16x16x16 tiles.
// M, N, K here must each be padded/divisible to multiples of 16. K=14336
// and N=4096 already are (896 and 256 tiles respectively, no padding
// needed). M is the problem: at M=1 or M=8, the host wrapper zero-pads up
// to 16 rows so the tile shape is legal -- meaning at batch=1, the tensor
// core computes 16 rows and only 1 is real; 15/16 of that matmul is
// wasted. This isn't a kernel bug, it's *why* LLM decoding (batch=1) is
// hard to make tensor-core-efficient in practice, independent of how well
// the kernel is written -- the same reason real serving systems batch
// requests before hitting the GEMM.
//
// W is stored PyTorch-Linear-style: [N, K] row-major (one row per output
// channel). We need B = W^T with shape [K, N] for the A @ B tensor-core
// convention. The trick: a [N, K] row-major buffer and a [K, N] col-major
// buffer are the exact same bytes in memory (W[n][k] at offset n*K+k is
// also "B[k][n], col-major, leading dim K" at the same offset). So W's
// raw pointer is loaded directly as matrix_b with wmma::col_major layout
// and ldm=K -- no transpose, no extra kernel, no extra memory pass.

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

__global__ void int8_gemm_v3_kernel(
    const int8_t* __restrict__ X,        // [M_padded, K] row-major
    const int8_t* __restrict__ W,        // [N, K] row-major == [K, N] col-major (ldm=K)
    const float* __restrict__ w_scale,   // [N]
    float x_scale,
    float* __restrict__ Y,               // [M_padded, N]
    int M_padded, int N, int K)
{
    int tile_m = blockIdx.y;   // which 16-row tile of M this block/warp owns
    int tile_n = blockIdx.x;   // which 16-col tile of N this block/warp owns
    int row0 = tile_m * WMMA_M;
    int col0 = tile_n * WMMA_N;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, int8_t, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, int8_t, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, int32_t> acc_frag;
    wmma::fill_fragment(acc_frag, 0);

    for (int k = 0; k < K; k += WMMA_K) {
        const int8_t* a_ptr = X + row0 * K + k;   // A tile top-left, row-major, ldm=K
        const int8_t* b_ptr = W + col0 * K + k;   // B tile top-left, col-major, ldm=K (see header note)

        wmma::load_matrix_sync(a_frag, a_ptr, K);
        wmma::load_matrix_sync(b_frag, b_ptr, K);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }

    __shared__ int32_t tile_smem[WMMA_M * WMMA_N];
    wmma::store_matrix_sync(tile_smem, acc_frag, WMMA_N, wmma::mem_row_major);
    __syncthreads();

    // One warp (32 threads) writes out a 16x16=256-element tile: 8 elements/thread.
    for (int idx = threadIdx.x; idx < WMMA_M * WMMA_N; idx += 32) {
        int local_row = idx / WMMA_N;
        int local_col = idx % WMMA_N;
        int g_row = row0 + local_row;
        int g_col = col0 + local_col;
        if (g_row < M_padded && g_col < N) {
            Y[g_row * N + g_col] = static_cast<float>(tile_smem[idx]) * x_scale * w_scale[g_col];
        }
    }
}

torch::Tensor int8_gemm_v3(
    torch::Tensor X,        // [M, K] int8, M need not be a multiple of 16
    torch::Tensor W,        // [N, K] int8
    torch::Tensor w_scale,  // [N] float32
    torch::Tensor x_scale)  // scalar float32
{
    TORCH_CHECK(X.is_cuda() && W.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(X.dtype() == torch::kInt8 && W.dtype() == torch::kInt8, "X, W must be int8");
    TORCH_CHECK(X.is_contiguous() && W.is_contiguous(), "X, W must be contiguous");
    TORCH_CHECK(X.size(1) == W.size(1), "K dimension mismatch");

    int M = X.size(0);
    int K = X.size(1);
    int N = W.size(0);

    TORCH_CHECK(K % WMMA_K == 0, "K must be divisible by 16 for wmma tensor-core tiles");
    TORCH_CHECK(N % WMMA_N == 0, "N must be divisible by 16 for wmma tensor-core tiles");

    int M_padded = ((M + WMMA_M - 1) / WMMA_M) * WMMA_M;

    torch::Tensor X_padded;
    if (M_padded != M) {
        X_padded = torch::zeros({M_padded, K}, X.options());
        X_padded.slice(0, 0, M).copy_(X);
    } else {
        X_padded = X;
    }

    auto Y_padded = torch::empty({M_padded, N}, X.options().dtype(torch::kFloat32));

    dim3 block(32, 1, 1);   // one warp per block; each warp owns one 16x16 output tile
    dim3 grid(N / WMMA_N, M_padded / WMMA_M);

    int8_gemm_v3_kernel<<<grid, block>>>(
        X_padded.data_ptr<int8_t>(),
        W.data_ptr<int8_t>(),
        w_scale.data_ptr<float>(),
        x_scale.item<float>(),
        Y_padded.data_ptr<float>(),
        M_padded, N, K);

    return (M_padded == M) ? Y_padded : Y_padded.slice(0, 0, M).contiguous();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int8_gemm_v3", &int8_gemm_v3, "Tensor-core (wmma) INT8 GEMM (v3)");
}
