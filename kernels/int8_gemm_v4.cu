// int8_gemm_v4.cu
//
// Rung 4: attacks the specific bottleneck v3's own numbers exposed, not a
// generic "more optimization" pass. v3 measured M=32 (512 blocks, zero
// padding waste) running proportionally FURTHER from cuBLAS than M=8 (256
// blocks, 50% padding waste) -- because v3 assigns exactly one warp to
// each 16x16 output tile, and that single warp walks the entire K=14336
// reduction alone: 896 sequential (load_matrix_sync x2 + mma_sync) steps,
// a long serial dependency chain with no parallelism within a tile.
// Doubling the block count doesn't shorten that chain -- it just runs more
// of the same long chains, competing for the same shared per-SM tensor
// core issue ports and global memory bandwidth.
//
// The fix: split each output tile's K-reduction across NUM_WARPS warps
// that cooperate on the SAME tile. Each warp accumulates a partial sum
// over K/NUM_WARPS of the k-tiles (strided, so it's correct even if K4
// isn't evenly divisible by NUM_WARPS), then all NUM_WARPS partial
// results are summed via shared memory before the single dequant+store.
// This shortens the per-tile critical path by roughly NUM_WARPS x, at the
// cost of NUM_WARPS x more resident threads per block.
//
// Note on "double buffering": the classic technique (stage global->shared
// in a ping-pong buffer so the next tile's load overlaps the current
// tile's compute) relies on cp.async, which is Ampere+ (sm_80) only --
// T4 is Turing (sm_75) and doesn't have it. wmma::load_matrix_sync here
// already reads straight from global memory into fragment registers (no
// explicit shared staging at all), so there's no cp.async-style pipeline
// to add on this hardware. The realistic equivalent on Turing is exactly
// what NUM_WARPS buys: more independent, concurrently-resident warps for
// the hardware warp scheduler to interleave, hiding load latency behind
// other warps' math instead of a software-managed buffer.

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16
#define NUM_WARPS 8
#define TILE_ELEMS (WMMA_M * WMMA_N)   // 256, and NUM_WARPS * 32 threads = 256 -- one thread per output element

__global__ void int8_gemm_v4_kernel(
    const int8_t* __restrict__ X,        // [M_padded, K] row-major
    const int8_t* __restrict__ W,        // [N, K] row-major == [K, N] col-major (ldm=K)
    const float* __restrict__ w_scale,   // [N]
    float x_scale,
    float* __restrict__ Y,               // [M_padded, N]
    int M_padded, int N, int K)
{
    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x;
    int row0 = tile_m * WMMA_M;
    int col0 = tile_n * WMMA_N;
    int warp_id = threadIdx.y;   // 0..NUM_WARPS-1

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, int8_t, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, int8_t, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, int32_t> acc_frag;
    wmma::fill_fragment(acc_frag, 0);

    // Strided K-split: warp `warp_id` handles k-tiles warp_id, warp_id+NUM_WARPS, ...
    // Correct regardless of whether K/WMMA_K divides evenly by NUM_WARPS.
    for (int k = warp_id * WMMA_K; k < K; k += NUM_WARPS * WMMA_K) {
        const int8_t* a_ptr = X + row0 * K + k;
        const int8_t* b_ptr = W + col0 * K + k;

        wmma::load_matrix_sync(a_frag, a_ptr, K);
        wmma::load_matrix_sync(b_frag, b_ptr, K);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }

    __shared__ int32_t partial[NUM_WARPS][TILE_ELEMS];
    wmma::store_matrix_sync(partial[warp_id], acc_frag, WMMA_N, wmma::mem_row_major);
    __syncthreads();

    // 256 threads (32 * NUM_WARPS=8), 256 output elements: one thread per element.
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int local_row = tid / WMMA_N;
    int local_col = tid % WMMA_N;
    int g_row = row0 + local_row;
    int g_col = col0 + local_col;

    int32_t sum = 0;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        sum += partial[w][tid];
    }

    if (g_row < M_padded && g_col < N) {
        Y[g_row * N + g_col] = static_cast<float>(sum) * x_scale * w_scale[g_col];
    }
}

torch::Tensor int8_gemm_v4(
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

    dim3 block(32, NUM_WARPS, 1);   // NUM_WARPS warps cooperate on one 16x16 output tile
    dim3 grid(N / WMMA_N, M_padded / WMMA_M);

    int8_gemm_v4_kernel<<<grid, block>>>(
        X_padded.data_ptr<int8_t>(),
        W.data_ptr<int8_t>(),
        w_scale.data_ptr<float>(),
        x_scale.item<float>(),
        Y_padded.data_ptr<float>(),
        M_padded, N, K);

    return (M_padded == M) ? Y_padded : Y_padded.slice(0, 0, M).contiguous();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int8_gemm_v4", &int8_gemm_v4, "Multi-warp K-split tensor-core INT8 GEMM (v4)");
}
