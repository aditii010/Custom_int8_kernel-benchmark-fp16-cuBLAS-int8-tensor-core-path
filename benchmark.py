"""
benchmark.py

Run on a CUDA GPU (Kaggle T4/P100, or any CUDA box). Fixes the three
methodology gaps the review called out on the first version of this project:

  1. Real weights. Loads Llama-3-8B layer-0 down_proj [4096, 14336] via
     data.py (real HF weights over HTTP range-fetch, ~112MB, no gating,
     falls back to clearly-labeled synthetic weights if offline).

  2. Real metrics. Reports cosine similarity AND relative L2 error AND
     max abs error AND mean abs error side by side (metrics.py) -- never
     calls any single one of these "accuracy".

  3. Honest latency accounting. Activation quantization is a real per-call
     cost (unlike weight quantization, which happens once at model-load
     time) -- so GEMM-only latency and quant+GEMM end-to-end latency are
     reported as two separate numbers, both compared against the FP16
     baseline. Reporting only GEMM-only latency would be the same kind of
     flattering-but-incomplete number the review flagged for accuracy.

Usage:
    python benchmark.py
"""

import time
import torch
from torch.utils.cpp_extension import load

import data
import quantize
import metrics

DEVICE = "cuda"
BATCH_SIZES = [1, 8, 32]
N_ITERS = 100
N_WARMUP = 10

print("Loading weight...")
W_fp16_cpu, source = data.load_llama_down_proj()
print(f"  source: {source}")
print(f"  shape: {tuple(W_fp16_cpu.shape)}  (Llama-3-8B mlp.down_proj: [hidden=4096, intermediate=14336])")

print("\nCompiling v1 (naive scalar) kernel...")
v1_ext = load(name="int8_gemm_ext_v1", sources=["kernels/int8_gemm_v1.cu"],
              extra_cuda_cflags=["-O3"], verbose=False)

cc_major, cc_minor = torch.cuda.get_device_capability()
print(f"GPU: {torch.cuda.get_device_name()} (compute capability {cc_major}.{cc_minor})")
if (cc_major, cc_minor) < (6, 1):
    raise RuntimeError(
        f"__dp4a requires compute capability >= 6.1; this GPU is {cc_major}.{cc_minor}. "
        f"Kaggle's P100 is CC 6.0 and does NOT support dp4a -- pick the T4 x2 accelerator "
        f"instead (Settings -> Accelerator -> GPU T4 x2). v1 (scalar, no dp4a) still runs "
        f"fine on P100 if you only want that comparison."
    )

print("Compiling v2 (dp4a vectorized) kernel...")
# No hardcoded -arch: let nvcc target the toolkit's default / the actual
# device torch reports above, so this works on whichever GPU Kaggle hands out.
v2_ext = load(name="int8_gemm_ext_v2", sources=["kernels/int8_gemm_v2.cu"],
              extra_cuda_cflags=["-O3"], verbose=False)

if (cc_major, cc_minor) < (7, 5):
    raise RuntimeError(
        f"int8 wmma tensor-core tiles require compute capability >= 7.5 (Turing); "
        f"this GPU is {cc_major}.{cc_minor}. v3 needs Kaggle's T4 accelerator."
    )

print("Compiling v3 (wmma tensor-core) kernel...")
v3_ext = load(name="int8_gemm_ext_v3", sources=["kernels/int8_gemm_v3.cu"],
              extra_cuda_cflags=["-O3"], verbose=False)

print("Compiling v4 (multi-warp K-split tensor-core) kernel...")
v4_ext = load(name="int8_gemm_ext_v4", sources=["kernels/int8_gemm_v4.cu"],
              extra_cuda_cflags=["-O3"], verbose=False)

# --- cuBLASLt INT8 tensor-core reference, via torch._int_mm() ---
# This is NOT cuBLAS's generic dense GEMM (that's the FP16 baseline above).
# torch._int_mm dispatches to cuBLASLt's IMMA path: int8 x int8 -> int32,
# routed through tensor cores by NVIDIA's own production library. This is
# the real apples-to-apples comparison for v3/v4 -- "did you beat a real
# int8 tensor-core implementation," not just "did you beat an FP16 GEMM."
#
# Known constraint (observed on this torch build): torch._int_mm requires
# M > 16 -- it cannot run at all at M=1 or M=8, exactly the decode batch
# sizes where v4 shows its largest win. That's reported explicitly below
# per batch size rather than silently skipped, because "the vendor's own
# packaged int8 path doesn't cover this shape" is itself a real, citable
# finding, not just a benchmarking inconvenience.
HAS_CUBLASLT_INT8 = False
try:
    _probe_a = torch.randint(-127, 127, (32, 32), dtype=torch.int8, device=DEVICE)
    _probe_b = torch.randint(-127, 127, (32, 32), dtype=torch.int8, device=DEVICE)
    torch._int_mm(_probe_a, _probe_b)
    HAS_CUBLASLT_INT8 = True
    print(f"cuBLASLt INT8 (torch._int_mm) available -- torch {torch.__version__} "
          f"(note: requires M > 16, so it will be skipped per-batch below for M<=16)")
except Exception as e:
    print(f"cuBLASLt INT8 (torch._int_mm) NOT available at all ({type(e).__name__}: {e}). "
          f"Skipping that comparison entirely -- likely needs a newer torch build. "
          f"v1-v4 vs FP16 still run below.")


def timeit(fn, n_iters=N_ITERS, n_warmup=N_WARMUP):
    for _ in range(n_warmup):
        out = fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        out = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_iters * 1000, out


# --- One-time cost: weight quantization at "model load" time. Reported
# once, excluded from per-call latency numbers below, because it happens
# exactly once per model load, not once per forward pass. ---
W_fp16 = W_fp16_cpu.to(DEVICE)
t0 = time.perf_counter()
W_int8, w_scale = quantize.quantize_weight_per_channel(W_fp16)
torch.cuda.synchronize()
weight_quant_ms = (time.perf_counter() - t0) * 1000
W_int8 = W_int8.to(DEVICE).contiguous()
w_scale = w_scale.to(DEVICE).float()
print(f"\nOne-time weight quantization: {weight_quant_ms:.2f} ms (paid once at load, not per-call)")

# torch._int_mm wants mat2 as [K, N]; our kernels want W as [N, K]. Both are
# one-time transposes of the (already quantized) weight, done once at load
# time, same accounting rule as weight quantization above.
if HAS_CUBLASLT_INT8:
    W_int8_T = W_int8.t().contiguous()   # [K, N]

IN_FEATURES = W_fp16.shape[1]
OUT_FEATURES = W_fp16.shape[0]

torch.manual_seed(0)

print(f"\nShape: X[M, {IN_FEATURES}] @ W[{OUT_FEATURES}, {IN_FEATURES}]^T -> Y[M, {OUT_FEATURES}]")
print("=" * 100)

for M in BATCH_SIZES:
    X_fp16 = (torch.randn(M, IN_FEATURES, device=DEVICE) * 0.5).half()

    # --- FP16 baseline (cuBLAS) ---
    fp16_ms, Y_fp16 = timeit(lambda: torch.matmul(X_fp16, W_fp16.t()))

    # --- Activation quantization overhead, measured on its own ---
    quant_ms, (X_int8, x_scale) = timeit(lambda: quantize.quantize_activation_dynamic(X_fp16))
    X_int8 = X_int8.to(DEVICE).contiguous()
    x_scale = x_scale.to(DEVICE).float()

    # --- GEMM-only latency (X already quantized) ---
    v1_gemm_ms, Y_v1 = timeit(lambda: v1_ext.int8_gemm_v1(X_int8, W_int8, w_scale, x_scale))
    v2_gemm_ms, Y_v2 = timeit(lambda: v2_ext.int8_gemm_v2(X_int8, W_int8, w_scale, x_scale))
    v3_gemm_ms, Y_v3 = timeit(lambda: v3_ext.int8_gemm_v3(X_int8, W_int8, w_scale, x_scale))
    v4_gemm_ms, Y_v4 = timeit(lambda: v4_ext.int8_gemm_v4(X_int8, W_int8, w_scale, x_scale))

    cublaslt_runs_here = HAS_CUBLASLT_INT8 and M > 16
    if cublaslt_runs_here:
        # GEMM-only: raw int8 GEMM, no dequant -- matches how v1-v4's
        # GEMM-only is measured, since dequant there is a tiny fused
        # final step inside the same kernel launch, not a separate cost.
        cublaslt_gemm_ms, cublaslt_acc = timeit(lambda: torch._int_mm(X_int8, W_int8_T))
        Y_cublaslt = quantize.dequantize(cublaslt_acc, x_scale, w_scale)   # untimed, for fidelity only

    # --- End-to-end latency: quantize activations AND run the GEMM, every call ---
    def v1_end_to_end():
        xq, xs = quantize.quantize_activation_dynamic(X_fp16)
        return v1_ext.int8_gemm_v1(xq.to(DEVICE), W_int8, w_scale, xs.to(DEVICE).float())

    def v2_end_to_end():
        xq, xs = quantize.quantize_activation_dynamic(X_fp16)
        return v2_ext.int8_gemm_v2(xq.to(DEVICE), W_int8, w_scale, xs.to(DEVICE).float())

    def v3_end_to_end():
        xq, xs = quantize.quantize_activation_dynamic(X_fp16)
        return v3_ext.int8_gemm_v3(xq.to(DEVICE), W_int8, w_scale, xs.to(DEVICE).float())

    def v4_end_to_end():
        xq, xs = quantize.quantize_activation_dynamic(X_fp16)
        return v4_ext.int8_gemm_v4(xq.to(DEVICE), W_int8, w_scale, xs.to(DEVICE).float())

    v1_e2e_ms, _ = timeit(v1_end_to_end)
    v2_e2e_ms, _ = timeit(v2_end_to_end)
    v3_e2e_ms, _ = timeit(v3_end_to_end)
    v4_e2e_ms, _ = timeit(v4_end_to_end)

    if cublaslt_runs_here:
        def cublaslt_end_to_end():
            xq, xs = quantize.quantize_activation_dynamic(X_fp16)
            xq, xs = xq.to(DEVICE), xs.to(DEVICE).float()
            acc = torch._int_mm(xq, W_int8_T)
            return quantize.dequantize(acc, xs, w_scale)
        cublaslt_e2e_ms, _ = timeit(cublaslt_end_to_end)

    m_padded = ((M + 15) // 16) * 16
    pad_note = f"  (tensor cores pad M={M} -> {m_padded}; {1 - M / m_padded:.0%} of that tile is wasted work)" if m_padded != M else ""

    print(f"\nBatch M={M}{pad_note}")
    print(f"  FP16 (cuBLAS) baseline            : {fp16_ms:8.4f} ms")
    print(f"  activation quantization overhead  : {quant_ms:8.4f} ms")
    print(f"  v1 GEMM-only   : {v1_gemm_ms:8.4f} ms  ({fp16_ms / v1_gemm_ms:5.2f}x vs FP16)")
    print(f"  v1 quant+GEMM  : {v1_e2e_ms:8.4f} ms  ({fp16_ms / v1_e2e_ms:5.2f}x vs FP16)  <- honest end-to-end number")
    print(f"  v2 GEMM-only   : {v2_gemm_ms:8.4f} ms  ({fp16_ms / v2_gemm_ms:5.2f}x vs FP16)")
    print(f"  v2 quant+GEMM  : {v2_e2e_ms:8.4f} ms  ({fp16_ms / v2_e2e_ms:5.2f}x vs FP16)  <- honest end-to-end number")
    print(f"  v3 GEMM-only   : {v3_gemm_ms:8.4f} ms  ({fp16_ms / v3_gemm_ms:5.2f}x vs FP16)")
    print(f"  v3 quant+GEMM  : {v3_e2e_ms:8.4f} ms  ({fp16_ms / v3_e2e_ms:5.2f}x vs FP16)  <- honest end-to-end number")
    print(f"  v4 GEMM-only   : {v4_gemm_ms:8.4f} ms  ({fp16_ms / v4_gemm_ms:5.2f}x vs FP16)")
    print(f"  v4 quant+GEMM  : {v4_e2e_ms:8.4f} ms  ({fp16_ms / v4_e2e_ms:5.2f}x vs FP16)  <- honest end-to-end number")
    if cublaslt_runs_here:
        print(f"  cuBLASLt(int8) GEMM-only  : {cublaslt_gemm_ms:8.4f} ms  ({fp16_ms / cublaslt_gemm_ms:5.2f}x vs FP16)  <- real NVIDIA int8 tensor-core reference")
        print(f"  cuBLASLt(int8) quant+GEMM : {cublaslt_e2e_ms:8.4f} ms  ({fp16_ms / cublaslt_e2e_ms:5.2f}x vs FP16)")
        print(f"  v4 vs cuBLASLt(int8) GEMM-only: {cublaslt_gemm_ms / v4_gemm_ms:5.2f}x  (>1.0 means v4 beat NVIDIA's own int8 tensor-core path, not just FP16)")
    elif HAS_CUBLASLT_INT8:
        print(f"  cuBLASLt(int8): skipped -- torch._int_mm requires M > 16, this batch is M={M}")
    print(f"  fidelity vs FP16 reference:")
    metrics.print_report("v1", Y_fp16.float(), Y_v1)
    metrics.print_report("v2", Y_fp16.float(), Y_v2)
    metrics.print_report("v3", Y_fp16.float(), Y_v3)
    metrics.print_report("v4", Y_fp16.float(), Y_v4)
    if cublaslt_runs_here:
        metrics.print_report("cuBLASLt(int8)", Y_fp16.float(), Y_cublaslt)

print("\n" + "=" * 100)
print("Read this table as: GEMM-only tells you what the kernel itself costs; quant+GEMM")
print("tells you what it actually costs to run this in place of an FP16 layer. v1->v2")
print("removed scalar arithmetic and uncoalesced loads (CUDA-core fixes); v2->v3 moves")
print("the multiply-accumulate onto tensor cores; v3->v4 splits each tile's K-reduction")
print("across 8 warps instead of 1, shortening the per-tile critical path. If v4 doesn't")
print("clearly beat v3 at M=32 (where v3's serial-K-chain cost was most visible), the")
print("bottleneck has moved somewhere else -- worth naming, not glossing over.")
if HAS_CUBLASLT_INT8:
    print()
    print("cuBLASLt(int8) is the real comparison for the 'did you beat cuBLAS' claim --")
    print("it's NVIDIA's own int8 tensor-core path (torch._int_mm, via cuBLASLt IMMA),")
    print("not the generic FP16 GEMM the rest of this table is measured against. If v4's")
    print("'vs cuBLASLt(int8)' ratio is >1.0x, that's the number worth quoting publicly --")
    print("it's a much stronger and much more specific claim than 'beat cuBLAS'.")
