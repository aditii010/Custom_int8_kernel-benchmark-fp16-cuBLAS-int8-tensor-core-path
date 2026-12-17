"""
metrics.py

The review's core complaint: cosine similarity alone is a weak, flattering
metric. cos_sim only measures the *angle* between the reference and
quantized output vectors -- a output that's uniformly scaled by 0.9x in
every element still scores ~1.0 on cosine similarity while being 10% wrong
in every single value. It hides exactly the kind of error INT8 quantization
actually introduces.

So we report four numbers, never call any of them "accuracy", and always
report them together:

  cosine_similarity   -- directional agreement. Near 1.0 is necessary but
                          not sufficient.
  relative_l2_error   -- ||approx - ref||_2 / ||ref||_2. The standard
                          "how far off, in aggregate" number.
  max_abs_error        -- worst single element. This is what tells you
                          whether a few outlier values are badly broken
                          even when the aggregate looks fine.
  mean_abs_error        -- average per-element error, in the same units as
                          the activations themselves (interpretable
                          directly against typical output magnitude).
"""

import torch


def cosine_similarity(ref: torch.Tensor, approx: torch.Tensor) -> float:
    a = ref.flatten().float()
    b = approx.flatten().float()
    return (torch.dot(a, b) / (a.norm() * b.norm())).item()


def relative_l2_error(ref: torch.Tensor, approx: torch.Tensor) -> float:
    ref = ref.float()
    approx = approx.float()
    return ((approx - ref).norm() / ref.norm()).item()


def max_abs_error(ref: torch.Tensor, approx: torch.Tensor) -> float:
    return (approx.float() - ref.float()).abs().max().item()


def mean_abs_error(ref: torch.Tensor, approx: torch.Tensor) -> float:
    return (approx.float() - ref.float()).abs().mean().item()


def full_report(ref: torch.Tensor, approx: torch.Tensor) -> dict:
    ref_mag = ref.float().abs().mean().item()
    mae = mean_abs_error(ref, approx)
    return {
        "cosine_similarity": cosine_similarity(ref, approx),
        "relative_l2_error": relative_l2_error(ref, approx),
        "max_abs_error": max_abs_error(ref, approx),
        "mean_abs_error": mae,
        "mean_abs_error_pct_of_output_magnitude": mae / ref_mag if ref_mag > 0 else float("nan"),
    }


def print_report(name: str, ref: torch.Tensor, approx: torch.Tensor):
    r = full_report(ref, approx)
    print(f"  [{name}] cos_sim={r['cosine_similarity']:.4f}  "
          f"rel_L2={r['relative_l2_error']:.4%}  "
          f"max_abs_err={r['max_abs_error']:.4f}  "
          f"mean_abs_err={r['mean_abs_error']:.5f} "
          f"({r['mean_abs_error_pct_of_output_magnitude']:.2%} of output magnitude)")
