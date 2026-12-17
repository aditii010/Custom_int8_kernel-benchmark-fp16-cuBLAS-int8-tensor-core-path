"""
quantize.py

Two different quantization strategies, and they're different on purpose:

Weight quantization: per-channel (one scale per output row), computed ONCE
at model-load time. Weights are fixed after training, so it's worth paying
a bit of upfront cost to squeeze out accuracy: each row of W gets its own
scale, fit exactly to that row's dynamic range.

Activation quantization: per-tensor, computed dynamically on every forward
pass, because activations change every call. This has to be cheap -- one
amax reduction over the whole tensor, one scale, done. This function's own
runtime is measured separately in benchmark.py as "quantization overhead",
since unlike weight quantization, it's NOT a one-time cost -- it's paid on
every single inference call and has to be included in any honest latency
comparison against FP16.
"""

import torch


def quantize_weight_per_channel(W: torch.Tensor):
    """W: [out_features, in_features] fp16. Returns (W_int8, scale[out_features])."""
    amax = W.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    W_int8 = torch.round(W.float() / scale).clamp(-127, 127).to(torch.int8)
    return W_int8, scale.squeeze(1).half()


def quantize_activation_dynamic(X: torch.Tensor):
    """X: [batch, in_features] fp16. Returns (X_int8, scale scalar)."""
    amax = X.float().abs().amax().clamp(min=1e-8)
    scale = amax / 127.0
    X_int8 = torch.round(X.float() / scale).clamp(-127, 127).to(torch.int8)
    return X_int8, scale.half()


def dequantize(acc_int32: torch.Tensor, x_scale: torch.Tensor, w_scale: torch.Tensor):
    """acc_int32: [M, out_features] int32. w_scale: [out_features]."""
    return acc_int32.float() * x_scale.float() * w_scale.float().unsqueeze(0)


if __name__ == "__main__":
    torch.manual_seed(0)
    W = (torch.randn(16, 32) * 0.02).half()
    Wq, w_scale = quantize_weight_per_channel(W)
    assert Wq.dtype == torch.int8 and w_scale.shape == (16,)

    X = (torch.randn(4, 32) * 0.5).half()
    Xq, x_scale = quantize_activation_dynamic(X)
    assert Xq.dtype == torch.int8 and x_scale.dim() == 0

    acc = Xq.to(torch.int32) @ Wq.to(torch.int32).t()
    Y = dequantize(acc, x_scale, w_scale)
    Y_ref = (X.float() @ W.float().t())
    err = (Y - Y_ref).abs().mean().item()
    print(f"self-test mean abs error on random [16,32] weight: {err:.6f}  (sanity check only)")
