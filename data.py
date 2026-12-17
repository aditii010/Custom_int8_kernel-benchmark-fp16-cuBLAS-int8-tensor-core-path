"""
data.py

Fetches ONE real Llama-3-8B weight tensor directly out of an HF safetensors
shard using HTTP Range requests -- no `transformers`, no `accelerate`, no
downloading the full ~16GB model. Verified against the real file:

    NousResearch/Meta-Llama-3-8B  (ungated mirror, no HF token needed)
    model.layers.0.mlp.down_proj.weight -> shape [4096, 14336], dtype BF16

which is exactly the [OUT_FEATURES, IN_FEATURES] shape this project already
benchmarks against. Only ~112MB is downloaded (the tensor itself), not the
~5GB shard it lives in.

How the range-fetch works:
  A .safetensors file is: [8 bytes: header length N] [N bytes: JSON header
  with byte offsets per tensor] [raw tensor bytes, back to back]. We fetch
  the 8-byte length, then the JSON header (a few KB), read the byte range
  for the tensor we want out of that header, then fetch exactly those bytes.
  Three small HTTP requests instead of one multi-GB download.

Falls back to a synthetic random weight (same shape, same init scale as
real Llama weights ~N(0, 0.02)) if offline -- clearly labeled as such,
never silently substituted.
"""

import json
import struct
import os
import torch

DEFAULT_REPO = "NousResearch/Meta-Llama-3-8B"  # ungated mirror of meta-llama/Meta-Llama-3-8B
CACHE_DIR = os.environ.get("INT8_GEMM_CACHE", "/kaggle/working/weight_cache")


def _shard_and_offsets(repo, filename, key):
    from huggingface_hub import hf_hub_url
    import requests

    url = hf_hub_url(repo, filename)
    r = requests.get(url, headers={"Range": "bytes=0-7"}, timeout=30)
    r.raise_for_status()
    header_len = struct.unpack("<Q", r.content)[0]

    r2 = requests.get(url, headers={"Range": f"bytes=8-{8 + header_len - 1}"}, timeout=30)
    r2.raise_for_status()
    header = json.loads(r2.content)
    meta = header[key]
    base = 8 + header_len
    start, end = meta["data_offsets"]
    return url, base + start, base + end, meta["shape"], meta["dtype"]


def _fetch_tensor(repo, filename, key, cache_path):
    import requests

    if cache_path and os.path.exists(cache_path):
        return torch.load(cache_path)

    url, start, end, shape, dtype = _shard_and_offsets(repo, filename, key)
    assert dtype == "BF16", f"expected BF16, got {dtype}"

    r = requests.get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
    r.raise_for_status()
    t = torch.frombuffer(bytearray(r.content), dtype=torch.bfloat16).reshape(shape).clone()

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(t, cache_path)
    return t


def load_llama_down_proj(layer=0, repo=DEFAULT_REPO, use_cache=True):
    """
    Returns (W, source_str) where W is fp16 [4096, 14336] and source_str
    says exactly where it came from -- so nothing downstream can accidentally
    present synthetic weights as real ones.
    """
    key = f"model.layers.{layer}.mlp.down_proj.weight"
    cache_path = os.path.join(CACHE_DIR, f"down_proj_layer{layer}.pt") if use_cache else None

    try:
        from huggingface_hub import hf_hub_download
        index_path = hf_hub_download(repo, "model.safetensors.index.json")
        weight_map = json.load(open(index_path))["weight_map"]
        filename = weight_map[key]

        W_bf16 = _fetch_tensor(repo, filename, key, cache_path)
        W = W_bf16.to(torch.float16)
        return W, f"real:{repo}:{key}"
    except Exception as e:
        print(f"[data.py] Could not fetch real weights ({type(e).__name__}: {e}). "
              f"Falling back to synthetic N(0, 0.02) weight of the same shape. "
              f"Metrics computed on synthetic weights are NOT representative -- "
              f"re-run with internet access before trusting the numbers.")
        torch.manual_seed(0)
        W = (torch.randn(4096, 14336) * 0.02).half()
        return W, "synthetic:randn(0,0.02)"


if __name__ == "__main__":
    W, source = load_llama_down_proj()
    print(f"source: {source}")
    print(f"shape: {tuple(W.shape)}, dtype: {W.dtype}")
    print(f"abs max: {W.abs().max().item():.4f}, abs mean: {W.abs().mean().item():.6f}")
