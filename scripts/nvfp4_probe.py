#!/usr/bin/env python3
"""NVFP4 feasibility probe for the MAGI-2-preview MoE expert weights.

A measuring tool only: nothing under ``inference/`` is changed and no quantised
checkpoint is written.  Subcommands:

  anatomy     safetensors headers of the checkpoint -> tensors, shapes, bytes
              (pure python, no torch).
  crosscheck  the NVFP4 quantiser in this file vs comfy_kitchen's own
              (run with the comfy env python; CPU, optionally the CUDA backend).
  weights     per-tensor / per-expert weight error and MoE output error of
              FP8 (the fork's code) and the NVFP4 variants on the real weights
              (run in the sandai/magi-2-preview image; imports the fork).
  size        bytes of the model with NVFP4 experts (pure arithmetic from the
              anatomy JSON).
  dequant     NVFP4 -> bf16 on the GPU, plain PyTorch and Triton, timed against
              the fork's FP8 -> bf16 (run in the image, under the GPU lock).
  routes      expert coverage, hot-set skew and adjacent-call cache coverage
              from MAGI2_MOE_DUMP_DIR files (CPU only).
  prefetch    bit-exact double-buffered NVFP4 staging on synthetic banks (GPU).
  caps        does this Triton have an FP4 dtype / FP4 tl.dot / the SM100
              e2m1 PTX conversion (run in either environment).

NVFP4 as ComfyUI defines it (comfy_kitchen 0.2.31, backends/eager/quantization.py
``quantize_nvfp4``; comfy_kitchen/tensor/nvfp4.py ``TensorCoreNVFP4Layout``):

  * a 2D matrix [rows, cols]; the block axis is the LAST dim, blocks of 16;
  * per-tensor fp32 scale s (default amax / (448 * 6));
  * per-block scale b = fp8_e4m3(clamp(block_amax / 6 / s, max=448));
  * codes = E2M1(clamp(x / (s * b), -6, 6)), round to nearest even,
    two codes per byte, even column in the HIGH nibble (hi_first=True);
  * block scales stored in the cuBLAS "tiled" order (float_utils.to_blocked);
  * value = E2M1_value(code) * s * b.

Expert tensors on disk are [E, in, out] (W_gate/W_up: [3072, 256, 1280],
W_down: [3072, 1280, 256]; the kernel computes x[T, in] @ W[e][in, out]).  The
2D NVFP4 form used here is  W.transpose(1, 2).reshape(E * out, in): one row per
(expert, output channel), the block axis is the INPUT dim, i.e. the axis the
kernel's tl.dot contracts over.  That is the axis along which a scaled-dot
(sum_k x_k * w_k over a 16-element block, times one block scale) can apply the
block scale after the block's partial sum, and it is the nn.Linear convention
([out_features, in_features]) ComfyUI's layout assumes.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERT_NAMES = ("W_gate", "W_up", "W_down")
F4_MAX = 6.0
F8_MAX = 448.0
BLOCK = 16

# ═══════════════════════════════════════════════════════════════════════════
#  anatomy (no torch)
# ═══════════════════════════════════════════════════════════════════════════

_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "U8": 1, "BOOL": 1, "F8_E4M3": 1}


def read_headers(ckpt_dir: str) -> tuple[list[dict], list[dict]]:
    tensors, shards = [], []
    for path in sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors"))):
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        meta = header.pop("__metadata__", None)
        data_bytes = 0
        for key, v in header.items():
            nbytes = v["data_offsets"][1] - v["data_offsets"][0]
            numel = math.prod(v["shape"]) if v["shape"] else 1
            assert nbytes == numel * _DTYPE_BYTES[v["dtype"]], key
            data_bytes += nbytes
            tensors.append(
                {"key": key, "dtype": v["dtype"], "shape": v["shape"], "bytes": nbytes, "numel": numel,
                 "shard": os.path.basename(path)}
            )
        shards.append(
            {"shard": os.path.basename(path), "file_bytes": os.path.getsize(path), "header_bytes": n,
             "data_bytes": data_bytes, "n_tensors": len(header), "metadata": meta}
        )
    return tensors, shards


def _category(key: str) -> str:
    if key.endswith(tuple("moe_mlp." + n for n in EXPERT_NAMES)):
        return "experts"
    if ".moe_mlp." in key:
        return "moe_router"  # gate, router.expert_bias, router.expert_bias_ema (EP-sharded too)
    return "other"


def cmd_anatomy(args) -> dict:
    tensors, shards = read_headers(args.ckpt)
    index_path = os.path.join(args.ckpt, "model.safetensors.index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    patterns: dict[tuple, dict] = {}
    cats: dict[str, dict] = {}
    by_dtype: dict[str, dict] = {}
    for t in tensors:
        pat = re.sub(r"\.\d+\.", ".N.", t["key"])
        k = (pat, t["dtype"], tuple(t["shape"]))
        p = patterns.setdefault(k, {"pattern": pat, "dtype": t["dtype"], "shape": t["shape"], "count": 0,
                                    "bytes_each": t["bytes"], "numel_each": t["numel"], "layers": [],
                                    "category": _category(t["key"])})
        p["count"] += 1
        m = re.search(r"\.layers\.(\d+)\.", t["key"])
        if m:
            p["layers"].append(int(m.group(1)))
        c = cats.setdefault(_category(t["key"]), {"tensors": 0, "params": 0, "bytes": 0, "by_dtype": {}})
        c["tensors"] += 1
        c["params"] += t["numel"]
        c["bytes"] += t["bytes"]
        d = c["by_dtype"].setdefault(t["dtype"], {"params": 0, "bytes": 0})
        d["params"] += t["numel"]
        d["bytes"] += t["bytes"]
        d = by_dtype.setdefault(t["dtype"], {"params": 0, "bytes": 0})
        d["params"] += t["numel"]
        d["bytes"] += t["bytes"]
    for p in patterns.values():
        ls = sorted(p["layers"])
        p["layers"] = f"{ls[0]}-{ls[-1]} ({len(ls)})" if ls else ""
        if ls and len(ls) != ls[-1] - ls[0] + 1:
            p["layers"] = ",".join(map(str, ls))
    # shard -> expert tensors
    shard_map: dict[str, list[str]] = {}
    for t in tensors:
        if _category(t["key"]) == "experts":
            m = re.search(r"layers\.(\d+)\..*\.(W_\w+)$", t["key"])
            shard_map.setdefault(t["shard"], []).append(f"L{m.group(1)}.{m.group(2)}")
    for s in shards:
        s["expert_tensors"] = shard_map.get(s["shard"], [])
    moe_layers = sorted({int(re.search(r"layers\.(\d+)\.", t["key"]).group(1)) for t in tensors
                         if _category(t["key"]) == "experts"})
    out = {
        "ckpt": args.ckpt,
        "n_shards": len(shards),
        "n_tensors": len(tensors),
        "index_total_size": index.get("metadata", {}).get("total_size"),
        "index_keys": len(index.get("weight_map", {})),
        "sum_data_bytes": sum(s["data_bytes"] for s in shards),
        "sum_file_bytes": sum(s["file_bytes"] for s in shards),
        "sum_header_bytes": sum(s["header_bytes"] + 8 for s in shards),
        "total_params": sum(t["numel"] for t in tensors),
        "categories": cats,
        "by_dtype": by_dtype,
        "moe_layers": moe_layers,
        "patterns": sorted(patterns.values(), key=lambda p: -p["bytes_each"] * p["count"]),
        "shards": shards,
    }
    print(f"shards {out['n_shards']}  tensors {out['n_tensors']}  params {out['total_params']:,}")
    print(f"data bytes {out['sum_data_bytes']:,}  file bytes {out['sum_file_bytes']:,}  "
          f"index total_size {out['index_total_size']}")
    for name, c in cats.items():
        print(f"  {name:11s} tensors {c['tensors']:5d} params {c['params']:>16,} bytes {c['bytes']:>16,} {c['by_dtype']}")
    print(f"MoE layers: {moe_layers[0]}-{moe_layers[-1]} ({len(moe_layers)})")
    for p in out["patterns"]:
        print(f"  {p['count']:3d} x {p['pattern']:62s} {p['dtype']:5s} {str(p['shape']):20s} "
              f"{p['bytes_each']:>13,} B  layers {p['layers']}")
    for s in shards:
        print(f"  {s['shard']}  {s['file_bytes']:>14,} B  {s['n_tensors']:4d} tensors  {' '.join(s['expert_tensors'])}")
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  NVFP4 quantiser (torch; no comfy / fork imports)
# ═══════════════════════════════════════════════════════════════════════════

_torch = None


def T():
    global _torch
    if _torch is None:
        import torch

        _torch = torch
    return _torch


_E4M3_TABLE: dict = {}


def e4m3_table(device):
    """The 127 non-negative finite e4m3 values, index == uint8 code (0x00..0x7E)."""
    torch = T()
    key = str(device)
    if key not in _E4M3_TABLE:
        vals = []
        for code in range(127):
            e, m = code >> 3, code & 7
            vals.append(m / 8.0 * 2.0**-6 if e == 0 else (1.0 + m / 8.0) * 2.0 ** (e - 7))
        _E4M3_TABLE[key] = torch.tensor(vals, dtype=torch.float32, device=device)
    return _E4M3_TABLE[key]


def e4m3_round_code(v):
    """fp32 >= 0 -> e4m3 code (uint8 index into e4m3_table), round to nearest even,
    saturating at 448.  Written independently of torch's float8 cast."""
    torch = T()
    table = e4m3_table(v.device)
    v = v.clamp(min=0.0, max=F8_MAX)
    lo = (torch.searchsorted(table, v.contiguous(), right=True) - 1).clamp_(0, 126)
    hi = (lo + 1).clamp_(max=126)
    d_lo = v - table[lo]
    d_hi = table[hi] - v
    up = (d_hi < d_lo) | ((d_hi == d_lo) & (lo % 2 == 1))
    return torch.where(up, hi, lo)


def e2m1_encode(a):
    """fp32 (already divided by the total scale) -> E2M1 code 0..15 (uint8).
    Round to nearest, ties to even code, saturate at +-6; sign bit = bit 3 and
    is kept for negative zero / values rounding to zero (as comfy_kitchen does)."""
    torch = T()
    m = a.abs().clamp_(max=F4_MAX)
    code = torch.where(m < 2.0, torch.round(m * 2.0), torch.where(m < 4.0, torch.round(m) + 2.0, torch.round(m * 0.5) + 4.0))
    code = code.to(torch.uint8)
    return code | (torch.signbit(a).to(torch.uint8) << 3)


_E2M1_LUT: dict = {}


def e2m1_lut(device, dtype=None):
    torch = T()
    dtype = dtype or torch.float32
    key = (str(device), dtype)
    if key not in _E2M1_LUT:
        v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        _E2M1_LUT[key] = torch.tensor(v + [-x for x in v], dtype=dtype, device=device)
    return _E2M1_LUT[key]


def default_scale(amax):
    """ComfyUI's default per-tensor scale, amax / (448 * 6).  TensorCoreNVFP4Layout.quantize
    does this division in the tensor's own dtype (bf16 for these weights) and then casts
    to fp32, so do the same to get the same fp32 scale bits."""
    torch = T()
    return (amax.to(torch.bfloat16) / (F8_MAX * F4_MAX)).to(torch.float32)


def nvfp4_amax_block_codes(xb, scale):
    """ComfyUI's block-scale rule.  xb: fp32 [..., nblk, 16]; scale: fp32 broadcastable
    to [..., nblk].  Returns e4m3 codes (int64) [..., nblk]."""
    torch = T()
    max_abs = xb.abs().amax(dim=-1)
    block_scale = max_abs.to(torch.float32) / F4_MAX
    return e4m3_round_code(block_scale / scale)


def nvfp4_codes(xb, scale, bcode):
    """E2M1 codes for xb [..., nblk, 16] given the per-tensor scale and block e4m3 codes."""
    torch = T()
    total = scale * e4m3_table(xb.device)[bcode]
    zero = total == 0
    total_safe = torch.where(zero, torch.ones_like(total), total)
    data = xb / total_safe.unsqueeze(-1)
    data = torch.where(zero.unsqueeze(-1), torch.zeros_like(data), data)
    return e2m1_encode(data)


def nvfp4_values(codes, scale, bcode):
    """Dequantise (fp32 maths): E2M1 value * (scale * block scale)."""
    total = scale * e4m3_table(codes.device)[bcode]
    return e2m1_lut(codes.device)[codes.long()] * total.unsqueeze(-1)


def nvfp4_mse_block_codes(xb, scale, bcode0, span=(-6, 6)):
    """Format-compatible improvement: per block, pick the e4m3 block-scale code
    in [code0+span[0], code0+span[1]] that minimises the block's squared error
    (code0 = the amax rule).  Still one e4m3 scale per 16 values."""
    torch = T()
    best_err = None
    best_code = bcode0.clone()
    for d in range(span[0], span[1] + 1):
        cand = (bcode0 + d).clamp_(1, 126)
        err = (nvfp4_values(nvfp4_codes(xb, scale, cand), scale, cand) - xb).square_().sum(dim=-1)
        if best_err is None:
            best_err, best_code = err, cand
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_code = torch.where(better, cand, best_code)
    # all-zero blocks keep the amax rule's code 0
    return torch.where(bcode0 == 0, bcode0, best_code)


def pack_nibbles(codes, hi_first=True):
    """[..., 2n] uint8 codes -> [..., n] bytes; even element in the high nibble by default."""
    even, odd = codes[..., 0::2], codes[..., 1::2]
    return (even << 4) | odd if hi_first else (odd << 4) | even


def unpack_nibbles(packed, hi_first=True):
    torch = T()
    hi, lo = packed >> 4, packed & 0x0F
    pair = (hi, lo) if hi_first else (lo, hi)
    return torch.stack(pair, dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def swizzle_block_scales(s):
    """[rows, nblk] -> cuBLAS tiled layout [roundup(rows,128), roundup(nblk,4)]
    (same permutation as comfy_kitchen.float_utils.to_blocked(flatten=False))."""
    torch = T()
    rows, cols = s.shape
    pr, pc = -(-rows // 128) * 128, -(-cols // 4) * 4
    if (pr, pc) != (rows, cols):
        p = torch.zeros((pr, pc), dtype=s.dtype, device=s.device)
        p[:rows, :cols] = s
        s = p
    t = s.view(pr // 128, 4, 32, pc // 4, 4)  # [rb, g, r32, cb, c]
    return t.permute(0, 3, 2, 1, 4).reshape(pr, pc)  # [rb, cb, r32, g, c]


def unswizzle_block_scales(b, rows, cols):
    pr, pc = -(-rows // 128) * 128, -(-cols // 4) * 4
    t = b.reshape(pr // 128, pc // 4, 32, 4, 4)
    return t.permute(0, 3, 2, 1, 4).reshape(pr, pc)[:rows, :cols]


def quantize_nvfp4(x, scale=None, hi_first=True, mse=False):
    """2D matrix -> (packed uint8 [rows, cols/2], block scales float8_e4m3fn in the
    tiled layout, fp32 scale): the same three tensors ComfyUI's
    TensorCoreNVFP4Layout.quantize produces ('' / '_scale' / '_scale_2')."""
    torch = T()
    assert x.dim() == 2 and x.shape[0] % BLOCK == 0 and x.shape[1] % BLOCK == 0
    if scale is None:
        scale = torch.amax(x.abs()) / (F8_MAX * F4_MAX)
    scale = torch.as_tensor(scale).to(device=x.device, dtype=torch.float32)
    rows, cols = x.shape
    xb = x.reshape(rows, cols // BLOCK, BLOCK)
    bcode = nvfp4_amax_block_codes(xb, scale)  # amax taken in x's dtype, like comfy
    xb = xb.float()
    if mse:
        bcode = nvfp4_mse_block_codes(xb, scale, bcode)
    codes = nvfp4_codes(xb, scale, bcode).view(rows, cols)
    block_scales = swizzle_block_scales(bcode.to(torch.uint8)).view(torch.float8_e4m3fn)
    return pack_nibbles(codes, hi_first), block_scales, scale


def dequantize_nvfp4(packed, scale, block_scales, dtype=None, hi_first=True):
    """Mirror of comfy_kitchen's eager dequantize_nvfp4 (scales multiplied in the
    output dtype, then value * total in the output dtype)."""
    torch = T()
    dtype = dtype or torch.bfloat16
    rows, cols = packed.shape[0], packed.shape[1] * 2
    vals = e2m1_lut(packed.device, dtype)[unpack_nibbles(packed, hi_first).long()]
    bs = unswizzle_block_scales(block_scales, rows, cols // BLOCK)
    total = scale.to(dtype) * bs.to(dtype)
    return (vals.view(rows, cols // BLOCK, BLOCK) * total.unsqueeze(-1)).view(rows, cols).to(dtype)


# ═══════════════════════════════════════════════════════════════════════════
#  crosscheck against comfy_kitchen (comfy env python)
# ═══════════════════════════════════════════════════════════════════════════


def _real_sample(ckpt, layer, name, experts, rows=None):
    """A few real experts as the 2D [n*out, in] bf16 matrix (CPU)."""
    from safetensors import safe_open

    torch = T()
    key = f"block.layers.{layer}.mlp.moe_mlp.{name}"
    path = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"][key]
    with safe_open(os.path.join(ckpt, path), framework="pt") as h:
        sl = h.get_slice(key)
        parts = [sl[e : e + 1] for e in experts]
    w = torch.cat(parts, 0).transpose(1, 2).contiguous()  # [n, out, in]
    return w.reshape(-1, w.shape[-1])


def cmd_crosscheck(args) -> dict:
    torch = T()
    import comfy_kitchen as ck
    from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout as Layout

    res: dict = {"torch": torch.__version__, "comfy_kitchen": getattr(ck, "__version__", "?"), "cases": []}
    ok_all = True

    # 0. primitive checks -------------------------------------------------
    # e4m3 rounding: ours vs torch's float8 cast, on a dense grid + all midpoints
    tab = e4m3_table("cpu")
    mids = (tab[1:] + tab[:-1]) / 2
    dense = torch.cat([torch.logspace(-12, 2.7, 2_000_001), tab, mids, torch.nextafter(mids, torch.tensor(0.0)),
                       torch.nextafter(mids, torch.tensor(1e9)), torch.tensor([0.0, 448.0, 447.9, 2.0**-10, 2.0**-9])])
    ours = tab[e4m3_round_code(dense)]
    theirs = dense.clamp(max=448).to(torch.float8_e4m3fn).to(torch.float32)
    prim_fp8 = bool((ours == theirs).all())
    cast_codes = dense.clamp(max=448).to(torch.float8_e4m3fn).view(torch.uint8).long()
    prim_fp8_codes = bool((cast_codes == e4m3_round_code(dense)).all())
    # e2m1 encode: ours vs comfy's _f32_to_floatx_unpacked on a dense grid incl. ties and -0.0
    from comfy_kitchen.float_utils import _f32_to_floatx_unpacked

    g = torch.cat([torch.linspace(-7, 7, 2_800_001), torch.arange(-28, 29) * 0.25, torch.tensor([-0.0, 0.0, 1e-9, -1e-9])]).float()
    prim_e2m1 = bool((e2m1_encode(g.clone()) == _f32_to_floatx_unpacked(torch.clamp(g, -6, 6), 2, 1)).all())
    res["primitives"] = {"e4m3_round_values_equal_torch_cast": prim_fp8, "e4m3_codes_equal_torch_cast": prim_fp8_codes,
                         "e2m1_encode_equal_comfy": prim_e2m1, "n_e4m3": int(dense.numel()), "n_e2m1": int(g.numel())}
    print("primitives:", res["primitives"])
    ok_all &= prim_fp8 and prim_fp8_codes and prim_e2m1

    # 1. full-path checks -------------------------------------------------
    gen = torch.Generator().manual_seed(0)
    cases = []
    x = torch.randn(256, 512, generator=gen)
    cases.append(("randn fp32 256x512", x))
    cases.append(("randn bf16 256x512", x.to(torch.bfloat16)))
    xo = torch.randn(384, 256, generator=gen) * torch.logspace(-7, 2, 384).unsqueeze(1)
    xo[5, 3] = 3000.0
    xo[17] = 0
    xo[40, :16] = 0
    xo[41, 7] = -0.0
    cases.append(("wide dynamic range (1e-7..1e2 rows, outlier, zero rows/blocks) fp32 384x256", xo))
    cases.append(("same, bf16", xo.to(torch.bfloat16)))
    if args.ckpt:
        for layer, name, experts in ((2, "W_gate", (0, 1)), (19, "W_up", (700, 3071)), (19, "W_down", (5, 1500)),
                                     (37, "W_down", (100, 2000)), (37, "W_gate", (9, 2222))):
            w = _real_sample(args.ckpt, layer, name, experts)
            cases.append((f"real L{layer}.{name} experts {experts} as [{w.shape[0]}, {w.shape[1]}] bf16", w))
            n_out = w.shape[0] // len(experts)
            cases.append((f"real L{layer}.{name} expert {experts[1]} alone [{n_out}, {w.shape[1]}] bf16", w[n_out:].contiguous()))

    def run_case(label, x, dev, backend):
        x = x.to(dev)
        q_ck, params = Layout.quantize(x)  # ComfyUI's default: scale = amax/(448*6)
        q_me, bs_me, s_me = quantize_nvfp4(x)
        same_scale = bool(torch.equal(params.scale, s_me))
        same_codes = bool(torch.equal(q_ck, q_me))
        same_bs = bool(torch.equal(params.block_scale.view(torch.uint8), bs_me.view(torch.uint8)))
        out = {"case": label, "backend": backend, "shape": list(x.shape), "scale": float(s_me),
               "same_scale": same_scale, "same_codes": same_codes, "same_block_scales": same_bs,
               "codes_mismatch": int((q_ck != q_me).sum()), "bs_mismatch": int((params.block_scale.view(torch.uint8) != bs_me.view(torch.uint8)).sum())}
        for dt in (torch.float32, torch.bfloat16):
            d_ck = ck.dequantize_nvfp4(q_ck, params.scale, params.block_scale, dt)
            d_me = dequantize_nvfp4(q_ck, params.scale, params.block_scale, dt)
            out[f"same_dequant_{str(dt).split('.')[-1]}"] = bool(torch.equal(d_ck, d_me))
            out[f"dequant_mismatch_{str(dt).split('.')[-1]}"] = int((d_ck != d_me).sum())
            out[f"dequant_maxrel_{str(dt).split('.')[-1]}"] = float(((d_ck.double() - d_me.double()).abs() / d_me.double().abs().clamp_min(1e-30)).max())
        d32 = dequantize_nvfp4(q_me, s_me, bs_me, torch.float32).double()
        out["rel_fro_err"] = float((d32 - x.double()).norm() / x.double().norm())
        # explicit per-tensor scale (the per-expert path uses this entry point)
        s2 = (x.abs().amax().float() / 1000.0)
        q2_ck, bs2_ck = ck.quantize_nvfp4(x, s2)
        q2_me, bs2_me, _ = quantize_nvfp4(x, s2)
        out["explicit_scale_same"] = bool(torch.equal(q2_ck, q2_me) and torch.equal(bs2_ck.view(torch.uint8), bs2_me.view(torch.uint8)))
        return out

    devs = [("cpu", "eager (CPU)")]
    if args.cuda:
        devs.append(("cuda", "cuda (_C.abi3.so, GPU)"))
    for dev, backend in devs:
        for label, x in cases:
            if dev == "cuda":
                # confirm which backend the registry picks
                from comfy_kitchen import registry

                impl = registry.get_implementation("quantize_nvfp4", kwargs={"x": x.to(dev), "per_tensor_scale": torch.ones((), device=dev)})
                backend = f"{impl.__module__}"
            try:
                out = run_case(label, x, dev, backend)
            except Exception as exc:  # noqa: BLE001  (comfy_kitchen's CUDA quantiser rejects fp32 input)
                res["cases"].append({"case": label, "backend": backend, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
                print(f"[{dev}] {label}: comfy_kitchen raised {type(exc).__name__}: {str(exc)[:120]}")
                ok_all &= dev == "cuda"
                continue
            res["cases"].append(out)
            flags = [out["same_scale"], out["same_codes"], out["same_block_scales"], out["same_dequant_float32"],
                     out["same_dequant_bfloat16"], out["explicit_scale_same"]]
            ok_all &= all(flags[:3]) and flags[5] and (all(flags) or dev == "cuda")
            print(f"[{dev}] {label}: scale={flags[0]} codes={flags[1]} blockscales={flags[2]} deq_f32={flags[3]} "
                  f"deq_bf16={flags[4]} explicit={flags[5]} relerr={out['rel_fro_err']:.4f}"
                  + ("" if all(flags) else f"  MISMATCH {out}"))

    # 2. the batched per-expert path used by `weights` == comfy on each expert alone
    if args.ckpt:
        w = _real_sample(args.ckpt, 19, "W_down", (5, 1500, 3000))  # [3*256, 1280]
        xb = w.float().view(3, 256, 80, 16)
        s = default_scale(xb.abs().amax(dim=(1, 2, 3))).reshape(3, 1, 1)
        bcode = nvfp4_amax_block_codes(xb, s)
        codes = nvfp4_codes(xb, s, bcode)
        same = True
        for i in range(3):
            q_ck, p = Layout.quantize(w[i * 256 : (i + 1) * 256].contiguous())
            same &= bool(torch.equal(q_ck, pack_nibbles(codes[i].reshape(256, 1280))))
            same &= bool(torch.equal(p.block_scale.view(torch.uint8), swizzle_block_scales(bcode[i].to(torch.uint8))))
            same &= bool(torch.equal(p.scale, s[i].reshape(())))
        res["batched_per_expert_equals_comfy_per_matrix"] = same
        ok_all &= same
        print("batched per-expert path == comfy per expert matrix:", same)
    res["all_bit_identical"] = bool(ok_all)
    print("ALL BIT-IDENTICAL:", ok_all)
    return res


def cmd_pr24check(args) -> dict:
    """Compare with upstream PR #24's packer (inference/flash_mh_moe/nvfp4_pack.py, extracted
    from branch pr24 into --pr24-dir; pure torch, CPU)."""
    torch = T()
    sys.path.insert(0, args.pr24_dir)
    from inference.flash_mh_moe.nvfp4_pack import pack_nvfp4

    res = {"cases": []}
    lut = e2m1_lut("cpu")
    for layer, name, experts in ((2, "W_gate", (0, 1, 2)), (19, "W_up", (700, 3071)), (19, "W_down", (5, 1500, 3000)),
                                 (37, "W_down", (100, 2000)), (34, "W_gate", (9, 2222))):
        w2d = _real_sample(args.ckpt, layer, name, experts)  # [n*out, in] bf16
        n = len(experts)
        x = w2d.view(n, -1, w2d.shape[-1])  # [n, out, in]
        fp4, sf, gs = pack_nvfp4(x.transpose(1, 2))  # PR takes the model layout [g, K=in, N=out]
        rows, cols = x.shape[1], x.shape[2]
        xb = x.float().view(n, rows, cols // BLOCK, BLOCK)
        s_comfy = default_scale(xb.abs().amax(dim=(1, 2, 3))).reshape(n, 1, 1)
        s_pr = gs.view(n, 1, 1)
        out = {"case": f"L{layer}.{name} experts {experts}", "fp4_shape": list(fp4.shape), "sf_shape": list(sf.shape), "gs_shape": list(gs.shape)}
        out["scale_equal_comfy_default"] = bool(torch.equal(s_comfy, s_pr))
        out["scale_max_rel_diff"] = float(((s_comfy - s_pr).abs() / s_pr).max())
        # with the PR's own fp32 scale: my block codes and E2M1 codes vs the PR's bytes
        bcode = nvfp4_amax_block_codes(xb, s_pr)
        out["block_scales_equal_given_pr_scale"] = bool(torch.equal(bcode.to(torch.uint8), sf.view(torch.uint8)))
        mine = nvfp4_codes(xb, s_pr, bcode).view(n, rows, cols)
        pr = torch.stack([fp4 & 15, fp4 >> 4], dim=-1).view(n, rows, cols)  # element 2i in the LOW nibble
        diff = mine != pr
        out["codes_total"] = int(mine.numel())
        out["codes_differ"] = int(diff.sum())
        ratio = (xb / (s_pr * e4m3_table("cpu")[bcode]).unsqueeze(-1)).view(n, rows, cols)[diff].abs()
        ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
        out["differing_codes_all_exact_ties"] = bool(diff.sum() == 0 or (ratio[:, None] - ties[None]).abs().min(dim=1).values.max() == 0)
        out["differing_codes_value_pairs"] = sorted({(float(lut[a]), float(lut[b])) for a, b in zip(mine[diff].long().tolist()[:5000], pr[diff].long().tolist()[:5000])})
        # value-level: PR codes with comfy-default scale -> how far from my comfy-compatible result
        d_pr = nvfp4_values(pr.view(n, rows, cols // BLOCK, BLOCK), s_pr, sf.view(torch.uint8).long())
        bc_c = nvfp4_amax_block_codes(xb, s_comfy)
        d_me = nvfp4_values(nvfp4_codes(xb, s_comfy, bc_c), s_comfy, bc_c)
        out["rel_fro_err_pr24"] = float((d_pr - xb).double().norm() / xb.double().norm())
        out["rel_fro_err_comfy_per_expert"] = float((d_me - xb).double().norm() / xb.double().norm())
        out["rel_diff_between_the_two_dequants"] = float((d_pr - d_me).double().norm() / xb.double().norm())
        res["cases"].append(out)
        print(out)
    return res


# ═══════════════════════════════════════════════════════════════════════════
#  weights: error on the real expert tensors + MoE output error
# ═══════════════════════════════════════════════════════════════════════════

VARIANTS = {
    # name: (per-tensor-scale granularity, block-scale rule, block axis)
    "nvfp4_global": ("global", "amax", "in"),  # ComfyUI default: one scale for the whole [E*out, in] matrix
    "nvfp4_expert": ("expert", "amax", "in"),  # each expert's [out, in] matrix is its own NVFP4 tensor
    "nvfp4_global_mse": ("global", "mse", "in"),
    "nvfp4_expert_mse": ("expert", "mse", "in"),
    "nvfp4_row": ("row", "amax", "in"),  # fp32 scale per (expert, output channel), like the fork's FP8 scale
    "nvfp4_row_mse": ("row", "mse", "in"),
    "nvfp4_expert_outaxis": ("expert", "amax", "out"),  # diagnostic: blocks along the OUTPUT dim instead
}


def _quantiles(v):
    torch = T()
    v = v.double().flatten()
    q = torch.quantile(v, torch.tensor([0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0], dtype=torch.float64, device=v.device))
    return dict(zip(["min", "p01", "p05", "p50", "p95", "p99", "max"], [float(x) for x in q]), mean=float(v.mean()))


def _nvfp4_variant(W, variant, global_amax, chunk):
    """W: bf16 [E, in, out] on device.  Returns (dequant fp32 [E, in, out], per-expert
    squared error, extras).  Quantisation is on the [E, out, in] view (block axis = in)
    unless the diagnostic 'out' axis is asked for."""
    torch = T()
    gran, rule, axis = VARIANTS[variant]
    E = W.shape[0]
    deq = torch.empty(W.shape, dtype=torch.float32, device=W.device)
    num = torch.empty(E, dtype=torch.float64, device=W.device)
    bcode_hist = torch.zeros(127, dtype=torch.int64, device=W.device)
    sat = 0  # elements clipped at +-6
    for e0 in range(0, E, chunk):
        w = W[e0 : e0 + chunk].float()
        x = w.transpose(1, 2).contiguous() if axis == "in" else w  # [n, rows, cols]; blocks along cols
        n, rows, cols = x.shape
        xb = x.view(n, rows, cols // BLOCK, BLOCK)
        if gran == "global":
            s = default_scale(global_amax).reshape(1, 1, 1)
        elif gran == "expert":
            s = default_scale(xb.abs().amax(dim=(1, 2, 3))).reshape(n, 1, 1)
        else:
            s = default_scale(xb.abs().amax(dim=(2, 3))).reshape(n, rows, 1)
        s = s.clamp_min(1e-30)
        bcode = nvfp4_amax_block_codes(xb, s)
        if rule == "mse":
            bcode = nvfp4_mse_block_codes(xb, s, bcode)
        codes = nvfp4_codes(xb, s, bcode)
        q = nvfp4_values(codes, s, bcode)
        sat += int(((codes & 7) == 7).sum())
        bcode_hist += torch.bincount(bcode.flatten(), minlength=127)
        num[e0 : e0 + chunk] = (q - xb).double().square_().sum(dim=(1, 2, 3))
        q = q.view(n, rows, cols)
        deq[e0 : e0 + chunk] = q.transpose(1, 2) if axis == "in" else q
        del w, x, xb, codes, q, bcode
    h = bcode_hist.double()
    nz = h.clone()
    extras = {
        "sat_frac_code7": sat / W.numel(),
        "block_scale_zero_frac": float(h[0] / h.sum()),
        "block_scale_subnormal_frac": float(h[1:8].sum() / h.sum()),
        "block_scale_at_448_frac": float(h[126] / h.sum()),
        "block_scale_code_p01_p50_p99": [int((nz.cumsum(0) / nz.sum() >= p).nonzero()[0]) for p in (0.01, 0.5, 0.99)],
    }
    return deq, num, extras


def _weight_stats(W, chunk):
    """Dynamic-range statistics of one expert tensor, bf16 [E, in, out]."""
    torch = T()
    E = W.shape[0]
    e_amax, e_ss, e_s4, row_ratio_min, row_ratio_med, blk_min_rel, row_crest = [], [], [], [], [], [], []
    blk_ratio_hist = torch.zeros(40, dtype=torch.int64, device=W.device)  # log2(expert_amax / block_amax) buckets
    blk_ratio_hist_g = torch.zeros(40, dtype=torch.int64, device=W.device)
    zeros = 0
    gmax = W.abs().amax().float()
    blk_crest_sum, blk_n = 0.0, 0
    for e0 in range(0, E, chunk):
        x = W[e0 : e0 + chunk].float().transpose(1, 2).contiguous()  # [n, out, in]
        n, rows, cols = x.shape
        zeros += int((x == 0).sum())
        am = x.abs().amax(dim=(1, 2))
        e_amax.append(am)
        e_ss.append(x.double().square().sum(dim=(1, 2)))
        e_s4.append(x.double().pow(4).sum(dim=(1, 2)))
        row_am = x.abs().amax(dim=2)  # [n, out]
        row_rms = x.square().mean(dim=2).sqrt()
        row_crest.append((row_am / row_rms.clamp_min(1e-30)).flatten())
        rr = row_am / am[:, None].clamp_min(1e-30)
        row_ratio_min.append(rr.amin(dim=1))
        row_ratio_med.append(rr.median(dim=1).values)
        xb = x.view(n, rows, cols // BLOCK, BLOCK)
        b_am = xb.abs().amax(dim=-1)  # [n, out, nblk]
        b_rms = xb.square().mean(dim=-1).sqrt()
        blk_crest_sum += float((b_am / b_rms.clamp_min(1e-30)).double().sum())
        blk_n += b_am.numel()
        rel = b_am / am[:, None, None].clamp_min(1e-30)
        blk_min_rel.append(rel.amin(dim=(1, 2)))
        blk_ratio_hist += torch.bincount((-torch.log2(rel.clamp_min(2.0**-39))).floor().long().clamp_(0, 39).flatten(), minlength=40)
        relg = b_am / gmax
        blk_ratio_hist_g += torch.bincount((-torch.log2(relg.clamp_min(2.0**-39))).floor().long().clamp_(0, 39).flatten(), minlength=40)
        del x, xb
    cat = torch.cat
    e_amax, e_ss, e_s4 = cat(e_amax), cat(e_ss), cat(e_s4)
    per = W.shape[1] * W.shape[2]
    e_rms = (e_ss / per).sqrt()
    hg = blk_ratio_hist_g.double() / blk_ratio_hist_g.sum()
    he = blk_ratio_hist.double() / blk_ratio_hist.sum()
    return {
        "global_amax": float(gmax),
        "global_rms": float((e_ss.sum() / W.numel()).sqrt()),
        "global_crest_amax_over_rms": float(gmax / (e_ss.sum() / W.numel()).sqrt()),
        "zero_frac": zeros / W.numel(),
        "zero_experts": int((e_amax == 0).sum()),
        "expert_amax": _quantiles(e_amax),
        "expert_rms": _quantiles(e_rms),
        "expert_crest_amax_over_rms": _quantiles(e_amax.double() / e_rms.clamp_min(1e-30)),
        "expert_amax_over_global_amax": _quantiles(e_amax / gmax),
        "expert_rms_max_over_min": float(e_rms.max() / e_rms[e_rms > 0].min()),
        "expert_kurtosis": _quantiles(e_s4 / per / (e_ss / per).square().clamp_min(1e-300)),
        "row_amax_over_expert_amax_min_per_expert": _quantiles(cat(row_ratio_min)),
        "row_amax_over_expert_amax_median_per_expert": _quantiles(cat(row_ratio_med)),
        "row_crest_amax_over_rms": _quantiles(cat(row_crest)[:: max(1, cat(row_crest).numel() // 2_000_000)]),
        "block_amax_over_expert_amax_min_per_expert": _quantiles(cat(blk_min_rel)),
        "block_crest_amax_over_rms_mean": blk_crest_sum / blk_n,
        # fraction of 16-blocks whose amax is 2^-k .. 2^-(k+1) of the (expert | global) amax
        "block_log2_ratio_hist_vs_expert_amax": [float(v) for v in he[:24]],
        "block_log2_ratio_hist_vs_global_amax": [float(v) for v in hg[:24]],
        # relative block scale under the default global scale is 448 * ratio; e4m3 is normal down to 2^-6,
        # subnormal to 2^-9: ratio < 2^-6/448 = 2^-14.8 is subnormal, < 2^-10/448 = 2^-18.8 rounds to zero
        "block_frac_ratio_below_2^-8_vs_global": float(hg[8:].sum()),
        "block_frac_ratio_below_2^-14_vs_global": float(hg[14:].sum()),
    }


def _err_summary(num, den):
    ok = den > 0
    rel = (num[ok] / den[ok]).sqrt()
    out = {"rel_fro": float((num.sum() / den.sum()).sqrt()), "per_expert": _quantiles(rel)}
    out["per_expert"]["std"] = float(rel.std())
    return out


def _moe_reference(x, gather_ids, probs, expert_offsets, num_experts, w, return_parts=False):
    """fp32 PyTorch reference MoE (copied from wt-bench/scripts/bench_moe_kernel.py
    `_torch_reference`, perf/moe-bench): one expert at a time, no bf16 rounding of
    intermediates.  w[name] is [E, in, out]."""
    torch = T()
    S, H, D = x.shape
    y = torch.zeros(S * H, D, device=x.device, dtype=torch.float32)
    offs = expert_offsets.tolist()
    x_flat = x.reshape(S * H, D)
    for e in range(len(offs) - 1):
        lo, hi = offs[e], offs[e + 1]
        if hi == lo:
            continue
        head = e // num_experts
        rows = gather_ids[lo:hi].long() * H + head
        xe = x_flat[rows].float()
        gate = xe @ w["W_gate"][e].float()
        up = xe @ w["W_up"][e].float()
        gate = gate.clamp(max=7.0)
        up = up.clamp(min=-7.0, max=7.0)
        hidden = gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
        out = (hidden @ w["W_down"][e].float()) * probs[lo:hi, None]
        y.index_add_(0, rows, out)
    return y.view(S, H, D)


def _rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def cmd_weights(args) -> dict:
    os.environ["MAGI2_MOE_FP8"] = "1"  # read in CoreMultiHeadMoE.__init__
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    torch = T()
    from safetensors import safe_open

    from inference.flash_mh_moe import flash_mh_moe_global_sort
    from inference.model.magi2_preview import CoreMultiHeadMoE, CoreMultiHeadMoEConfig

    dev = torch.device(args.device)
    H = 12  # configs/magi2_preview.json: hidden 3072 / d_head 256; checked against the tensor shapes below
    wmap = json.load(open(os.path.join(args.ckpt, "model.safetensors.index.json")))["weight_map"]
    variants = args.variants.split(",")
    result = {"device": str(dev), "torch": torch.__version__, "layers": {}, "variants": variants,
              "tokens": args.tokens, "seed": args.seed}

    for layer in [int(v) for v in args.layers.split(",")]:
        t_layer = time.time()
        pre = f"block.layers.{layer}.mlp.moe_mlp."
        W, small = {}, {}
        for name in EXPERT_NAMES + ("gate", "router.expert_bias", "router.expert_bias_ema"):
            with safe_open(os.path.join(args.ckpt, wmap[pre + name]), framework="pt") as h:
                t = h.get_tensor(pre + name)
            (W if name in EXPERT_NAMES else small)[name] = t.to(dev)
        E, d_in, d_out = W["W_gate"].shape
        NE = E // H
        assert E == H * 256 and tuple(small["gate"].shape) == (E, d_in)
        blk = f"block.layers.{layer}.mlp."
        for name in ("pre_norm.weight", "split_linear.weight"):
            with safe_open(os.path.join(args.ckpt, wmap[blk + name]), framework="pt") as h:
                small[name] = h.get_tensor(blk + name).to(dev).float()
        assert W["W_down"].shape == (E, d_out, d_in) and all(w.dtype == torch.bfloat16 for w in W.values())
        print(f"== layer {layer}: loaded in {time.time() - t_layer:.1f}s  E={E} ({H} heads x {NE})  W_gate {tuple(W['W_gate'].shape)}", flush=True)
        L = {"shapes": {n: list(w.shape) for n, w in W.items()}, "stats": {}, "weight_error": {n: {} for n in EXPERT_NAMES},
             "moe_output": {}, "extras": {n: {} for n in EXPERT_NAMES}}

        den = {}
        for name in EXPERT_NAMES:
            L["stats"][name] = _weight_stats(W[name], args.chunk)
            den[name] = torch.cat([W[name][e0 : e0 + args.chunk].double().square().sum(dim=(1, 2)) for e0 in range(0, E, args.chunk)])
            s = L["stats"][name]
            print(f"  stats {name}: amax {s['global_amax']:.4g} rms {s['global_rms']:.4g} crest {s['global_crest_amax_over_rms']:.1f} "
                  f"expert crest p50/max {s['expert_crest_amax_over_rms']['p50']:.1f}/{s['expert_crest_amax_over_rms']['max']:.1f} "
                  f"expert_amax/global min/p50 {s['expert_amax_over_global_amax']['min']:.3g}/{s['expert_amax_over_global_amax']['p50']:.3g} "
                  f"zero_frac {s['zero_frac']:.2e}", flush=True)

        # the fork's module: FP8 storage, production quantiser, real router
        cfg = CoreMultiHeadMoEConfig(hidden_size=H * d_in, num_heads=H, num_experts=NE, top_k=6,
                                     expert_intermediate_size=d_out, num_layers=40, params_dtype=torch.bfloat16,
                                     score_func="sigmoid", route_norm=True, route_scale=4.9)
        module = CoreMultiHeadMoE(cfg)
        assert module.fp8_experts and module.ep_size == 1 and module.local_flatten_num_experts == E
        module = module.to(dev).requires_grad_(False)
        with torch.no_grad():
            module.gate.copy_(small["gate"])
            module.router.expert_bias.copy_(small["router.expert_bias_ema"])  # what the loader does by default
            module.router.expert_bias_ema.copy_(small["router.expert_bias_ema"])

        # MoE inputs (all synthetic; no real activations were captured):
        #  real_router  x ~ N(0,1) per element; routing by the layer's REAL router (real gate + EMA
        #               bias, the fork's _route) applied to that x
        #  random_top6  same x; 6 experts per (token, head) drawn uniformly, the same probabilities
        #  splitlin     x = split_linear(pre_norm.weight[modality m] * z), z ~ N(0,1): the layer's real
        #               RMSNorm gain and real split_linear in front of the MoE (as in the block's
        #               forward) on a unit-RMS input; routing by the real router.  One third of the
        #               tokens per modality slice of pre_norm.weight (3 x 3072).
        gen = torch.Generator(device=dev).manual_seed(args.seed + layer)
        x = torch.randn(args.tokens, H, d_in, device=dev, generator=gen).to(torch.bfloat16)
        z = torch.randn(args.tokens, H * d_in, device=dev, generator=gen)
        z = z / z.square().mean(dim=-1, keepdim=True).sqrt()
        n_mod = small["pre_norm.weight"].numel() // (H * d_in)
        gain = small["pre_norm.weight"].view(n_mod, H * d_in)[torch.arange(args.tokens, device=dev) * n_mod // args.tokens]
        x_sl = ((z * gain) @ small["split_linear.weight"].T).view(args.tokens, H, d_in).to(torch.bfloat16)
        routings = {}
        with torch.no_grad():
            tp, ti = module._route(x)
            routings["real_router"] = (x,) + tuple(flash_mh_moe_global_sort(topk_probs=tp, topk_indices=ti, num_experts=NE))
            ti_r = torch.rand(ti.shape[0], ti.shape[1], NE, device=dev, generator=gen).topk(6, dim=-1).indices.to(ti.dtype)
            perm = torch.argsort(torch.rand(tp.shape, device=dev, generator=gen), dim=-1)
            routings["random_top6"] = (x,) + tuple(flash_mh_moe_global_sort(topk_probs=torch.gather(tp, -1, perm), topk_indices=ti_r, num_experts=NE))
            tp2, ti2 = module._route(x_sl)
            routings["splitlin"] = (x_sl,) + tuple(flash_mh_moe_global_sort(topk_probs=tp2, topk_indices=ti2, num_experts=NE))
        L["routing"] = {"topk_probs_shape": list(tp.shape), "topk_indices_shape": list(ti.shape)}
        for rname, (xx, gid, pr, eo) in routings.items():
            cnt = (eo[1:] - eo[:-1]).double()
            L["routing"][rname] = {"pairs": int(gid.numel()), "experts_used": int((cnt > 0).sum()), "max_load": int(cnt.max()),
                                   "median_load": float(cnt.median()), "prob_mean": float(pr.mean()), "prob_max": float(pr.max()),
                                   "x_rms": float(xx.float().square().mean().sqrt()),
                                   "x_rms_per_head_min_max": [float(v) for v in xx.float().square().mean(dim=(0, 2)).sqrt().aminmax()]}
        print(f"  routing: {L['routing']}", flush=True)

        def moe(w):
            with torch.no_grad():
                return {r: _moe_reference(xx, gid, pr, eo, NE, w) for r, (xx, gid, pr, eo) in routings.items()}

        y_ref = moe(W)
        for r, y in y_ref.items():
            L["routing"][r]["ref_out_rms"] = float(y.double().square().mean().sqrt())

        def record(vname, deq, nums, extras):
            for name in (EXPERT_NAMES if nums else ()):
                L["weight_error"][name][vname] = _err_summary(nums[name], den[name])
                L["weight_error"][name][vname]["per_expert_rel"] = [round(float(v), 6) for v in (nums[name] / den[name].clamp_min(1e-300)).sqrt()[:: args.keep_every]]
                if extras.get(name):
                    L["extras"][name][vname] = extras[name]
            y = moe(deq)
            L["moe_output"][vname] = {}
            for r in y:
                per_head = [_rel(y[r][:, h], y_ref[r][:, h]) for h in range(H)]
                d = (y[r].double() - y_ref[r].double())
                cos = float((y[r].double() * y_ref[r].double()).sum() / (y[r].double().norm() * y_ref[r].double().norm()))
                tok = (d.square().sum(-1) / y_ref[r].double().square().sum(-1).clamp_min(1e-300)).sqrt()
                L["moe_output"][vname][r] = {"rel_l2": _rel(y[r], y_ref[r]), "cosine": cos, "per_head_min": min(per_head),
                                             "per_head_max": max(per_head), "per_token_head": _quantiles(tok)}
            mo = L["moe_output"][vname]
            if not nums:
                print(f"  {vname:28s} MoE out rel real_router {mo['real_router']['rel_l2']:.4f} random {mo['random_top6']['rel_l2']:.4f} "
                      f"splitlin {mo['splitlin']['rel_l2']:.4f}", flush=True)
                return
            we = L["weight_error"]
            print(f"  {vname:22s} W err gate/up/down {we['W_gate'][vname]['rel_fro']:.4f}/{we['W_up'][vname]['rel_fro']:.4f}/{we['W_down'][vname]['rel_fro']:.4f} "
                  f"(per-expert max {we['W_gate'][vname]['per_expert']['max']:.3f}/{we['W_up'][vname]['per_expert']['max']:.3f}/{we['W_down'][vname]['per_expert']['max']:.3f})  "
                  f"MoE out rel real_router {mo['real_router']['rel_l2']:.4f} random {mo['random_top6']['rel_l2']:.4f} splitlin {mo['splitlin']['rel_l2']:.4f}  "
                  f"[{time.time() - t_layer:.0f}s]", flush=True)

        # (a) FP8: the fork's own load_expert_weight_ / _expert_weight
        with torch.no_grad():
            deq, nums = {}, {}
            for name in EXPERT_NAMES:
                module.load_expert_weight_(name, W[name])
                deq[name] = module._expert_weight(name)
                assert deq[name].dtype == torch.bfloat16
                nums[name] = torch.cat([(deq[name][e0 : e0 + args.chunk].double() - W[name][e0 : e0 + args.chunk].double()).square_().sum(dim=(1, 2))
                                        for e0 in range(0, E, args.chunk)])
            record("fp8_fork", deq, nums, {})
            del deq
            for vname in variants:
                deq, nums, extras = {}, {}, {}
                for name in EXPERT_NAMES:
                    gmax = W[name].abs().amax().float()
                    deq[name], nums[name], extras[name] = _nvfp4_variant(W[name], vname, gmax, args.chunk)
                if args.bf16_feed and vname == "nvfp4_expert_mse":
                    # same values rounded to bf16, as today's bf16 kernel would consume them
                    d16 = {n: v.to(torch.bfloat16) for n, v in deq.items()}
                    n16 = {n: torch.cat([(d16[n][e0 : e0 + args.chunk].double() - W[n][e0 : e0 + args.chunk].double()).square_().sum(dim=(1, 2))
                                         for e0 in range(0, E, args.chunk)]) for n in EXPERT_NAMES}
                    record(vname + "_as_bf16", d16, n16, {})
                    del d16
                record(vname, deq, nums, extras)
                if vname == args.sensitivity_variant:
                    # which of the three tensors costs the output error: quantise only one, keep two in bf16
                    for only in EXPERT_NAMES:
                        record(f"{vname}__only_{only}", {n: (deq[n] if n == only else W[n]) for n in EXPERT_NAMES}, {}, {})
                    for only in EXPERT_NAMES:
                        with torch.no_grad():
                            module.load_expert_weight_(only, W[only])
                            record(f"fp8_fork__only_{only}", {n: (module._expert_weight(n) if n == only else W[n]) for n in EXPERT_NAMES}, {}, {})
                del deq
        L["seconds"] = time.time() - t_layer
        result["layers"][str(layer)] = L
        del W, module, x, x_sl, routings, y_ref
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            result["max_memory_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return result


# ═══════════════════════════════════════════════════════════════════════════
#  impl: the model's own NVFP4 path (MAGI2_MOE_QUANT=nvfp4) on real weights
# ═══════════════════════════════════════════════════════════════════════════


def _build_moe(quant: str, heads: int, dev):
    """A real CoreMultiHeadMoE in the requested storage mode ('nvfp4' | 'fp8' | 'bf16')."""
    torch = T()
    from inference.model.magi2_preview import CoreMultiHeadMoE, CoreMultiHeadMoEConfig

    os.environ["MAGI2_MOE_QUANT"] = "nvfp4" if quant == "nvfp4" else ""
    os.environ["MAGI2_MOE_FP8"] = "1" if quant == "fp8" else "0"
    cfg = CoreMultiHeadMoEConfig(hidden_size=heads * 256, num_heads=heads, num_experts=256, top_k=6,
                                 expert_intermediate_size=1280, num_layers=40, params_dtype=torch.bfloat16,
                                 score_func="sigmoid", route_norm=True, route_scale=4.9)
    m = CoreMultiHeadMoE(cfg)
    assert m.nvfp4_experts == (quant == "nvfp4") and m.fp8_experts == (quant == "fp8")
    return m.to(dev).requires_grad_(False)


def cmd_impl(args) -> dict:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    torch = T()
    from safetensors import safe_open

    from inference.flash_mh_moe import flash_mh_moe_fwd, flash_mh_moe_global_sort
    from inference.flash_mh_moe.nvfp4 import file_layout_from_device, nvfp4_dequant_reference

    dev = torch.device("cuda")
    wmap = json.load(open(os.path.join(args.ckpt, "model.safetensors.index.json")))["weight_map"]
    H = 12
    res = {"layers": {}, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    for layer in [int(v) for v in args.layers.split(",")]:
        t0 = time.time()
        pre = f"block.layers.{layer}.mlp.moe_mlp."
        W, small = {}, {}
        for name in EXPERT_NAMES + ("gate", "router.expert_bias_ema"):
            with safe_open(os.path.join(args.ckpt, wmap[pre + name]), framework="pt") as h:
                (W if name in EXPERT_NAMES else small)[name] = h.get_tensor(pre + name).to(dev)
        E = W["W_gate"].shape[0]
        L = {"checks": {}, "moe_output": {}, "timing_1536": {}}
        mods = {}
        for quant in ("nvfp4", "fp8"):
            m = _build_moe(quant, H, dev)
            m.gate.copy_(small["gate"])
            m.router.expert_bias.copy_(small["router.expert_bias_ema"])
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for name in EXPERT_NAMES:
                m.load_expert_weight_(name, W[name])
            torch.cuda.synchronize()
            L[f"load_expert_weight_seconds_3_tensors_3072_experts_{quant}"] = time.perf_counter() - t1
            mods[quant] = m
        m = mods["nvfp4"]
        # 1. codes/scales held by the model == this script's comfy-compatible quantiser (per-expert scale)
        # 2. _expert_weight == round_bf16(fp32 reference), bit for bit
        ok_codes = ok_bs = ok_scale = ok_deq = ok_ref2 = True
        werr = {}
        for name in EXPERT_NAMES:
            w = W[name]
            deq = m._expert_weight(name)
            assert deq.dtype == torch.bfloat16 and deq.shape == w.shape and deq.is_contiguous()
            ok_ref2 &= bool(torch.equal(deq, nvfp4_dequant_reference(getattr(m, name), getattr(m, name + "_bscale"), getattr(m, name + "_scale"))))
            f_codes, f_bs = file_layout_from_device(getattr(m, name), getattr(m, name + "_bscale"))
            num = torch.zeros((), dtype=torch.float64, device=dev)
            for e0 in range(0, E, args.chunk):
                x = w[e0 : e0 + args.chunk].float().transpose(1, 2).contiguous()
                n, rows, cols = x.shape
                xb = x.view(n, rows, cols // BLOCK, BLOCK)
                s = default_scale(xb.abs().amax(dim=(1, 2, 3))).reshape(n, 1, 1)
                bcode = nvfp4_amax_block_codes(xb, s)
                codes = nvfp4_codes(xb, s, bcode)
                ok_codes &= bool(torch.equal(pack_nibbles(codes.view(n, rows, cols)), f_codes[e0 : e0 + args.chunk]))
                ok_bs &= all(bool(torch.equal(swizzle_block_scales(bcode[i].to(torch.uint8)), f_bs[e0 + i])) for i in range(0, n, 37))
                ok_scale &= bool(torch.equal(s.reshape(n), getattr(m, name + "_scale")[e0 : e0 + args.chunk]))
                ref = nvfp4_values(codes, s, bcode).view(n, rows, cols).to(torch.bfloat16).transpose(1, 2)
                ok_deq &= bool(torch.equal(ref, deq[e0 : e0 + args.chunk]))
                num += (deq[e0 : e0 + args.chunk].double() - w[e0 : e0 + args.chunk].double()).square_().sum()
            werr[name] = float((num / w.double().square().sum()).sqrt())
            del deq
        L["checks"] = {"codes_equal_probe_quantiser": ok_codes, "block_scales_equal_probe_quantiser_tiled": ok_bs,
                       "scales_equal": ok_scale, "expert_weight_bit_exact_vs_probe_fp32_then_cast": ok_deq,
                       "expert_weight_bit_exact_vs_module_reference": ok_ref2}
        L["weight_rel_fro_nvfp4"] = werr

        # 3. release / restore / reload round trip
        before = {n: m._expert_weight(n) for n in EXPERT_NAMES}
        alloc0 = torch.cuda.memory_allocated()
        freed = m.release_expert_storage_()
        released = m.expert_storage_released()
        alloc1 = torch.cuda.memory_allocated()
        m.restore_expert_storage_()
        for name in EXPERT_NAMES:
            m.load_expert_weight_(name, W[name])
        L["checks"]["release_restore_reload_identical"] = bool(released and all(torch.equal(before[n], m._expert_weight(n)) for n in EXPERT_NAMES))
        L["release_freed_gib"] = freed / 2**30
        L["release_allocated_drop_gib"] = (alloc0 - alloc1) / 2**30
        del before

        # 4. MoE output: same synthetic scenarios (same seed, same draws) as `weights`
        gen = torch.Generator(device=dev).manual_seed(args.seed + layer)
        x = torch.randn(args.tokens, H, 256, device=dev, generator=gen).to(torch.bfloat16)
        torch.randn(args.tokens, H * 256, device=dev, generator=gen)  # the `splitlin` draw of `weights`
        tp, ti = m._route(x)
        sc = {"real_router": flash_mh_moe_global_sort(topk_probs=tp, topk_indices=ti, num_experts=256)}
        ti_r = torch.rand(ti.shape[0], ti.shape[1], 256, device=dev, generator=gen).topk(6, dim=-1).indices.to(ti.dtype)
        perm = torch.argsort(torch.rand(tp.shape, device=dev, generator=gen), dim=-1)
        sc["random_top6"] = flash_mh_moe_global_sort(topk_probs=torch.gather(tp, -1, perm), topk_indices=ti_r, num_experts=256)
        for r, (gid, pr, eo) in sc.items():
            y_ref = _moe_reference(x, gid, pr, eo, 256, W)
            out = {}
            for quant in ("fp8", "nvfp4"):
                wq = {n: mods[quant]._expert_weight(n) for n in EXPERT_NAMES}
                out[f"{quant}_vs_bf16__fp32_reference_maths"] = _rel(_moe_reference(x, gid, pr, eo, 256, wq), y_ref)
                y_k = flash_mh_moe_fwd(x=x, gather_ids=gid, probs=pr, expert_offsets=eo, **wq).float()
                out[f"{quant}_triton_kernel_vs_bf16_fp32_reference"] = _rel(y_k, y_ref)
                del wq
            y_k = flash_mh_moe_fwd(x=x, gather_ids=gid, probs=pr, expert_offsets=eo, **W).float()
            out["bf16_triton_kernel_vs_bf16_fp32_reference"] = _rel(y_k, y_ref)
            L["moe_output"][r] = out
        del mods, m, x

        # 5. conversion time at one GPU's share (1536 experts), both modes
        for quant in ("fp8", "nvfp4"):
            m6 = _build_moe(quant, 6, dev)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for name in EXPERT_NAMES:
                m6.load_expert_weight_(name, W[name][:1536])
            torch.cuda.synchronize()
            L["timing_1536"][f"{quant}_load_expert_weight_seconds_3_tensors"] = time.perf_counter() - t1
            for name in EXPERT_NAMES:
                L["timing_1536"][f"{quant}_{name}"] = _time_gpu(lambda: m6._expert_weight(name), calls=args.calls)
            stored = sum(t.numel() * t.element_size() for t in m6._expert_storage_tensors())
            stored += sum(getattr(m6, n + "_scale").numel() * 4 for n in EXPERT_NAMES)
            L["timing_1536"][f"{quant}_stored_bytes_3_tensors"] = stored
            del m6
        L["seconds"] = time.time() - t0
        res["layers"][str(layer)] = L
        print(f"== layer {layer}: {json.dumps(L)}", flush=True)
        del W
        torch.cuda.empty_cache()
    res["all_checks_pass"] = all(all(L["checks"].values()) for L in res["layers"].values())
    print("ALL CHECKS PASS:", res["all_checks_pass"])
    return res


def cmd_realinputs(args) -> dict:
    """MoE output error on REAL activations and routing captured by MAGI2_MOE_DUMP_DIR
    (rank 0 of an ep_size-2 run: all tokens x the 6 local heads = experts 0..1535)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    torch = T()
    from safetensors import safe_open

    from inference.flash_mh_moe import flash_mh_moe_fwd, flash_mh_moe_global_sort
    from inference.flash_mh_moe.nvfp4 import nvfp4_dequant_experts, nvfp4_quantize_experts, pack_device_layout

    dev = torch.device("cuda")
    wmap = json.load(open(os.path.join(args.ckpt, "model.safetensors.index.json")))["weight_map"]
    res = {"dumps": {}}
    for path in sorted(glob.glob(os.path.join(args.dump_dir, "moe_key*_call*.pt"))):
        t0 = time.time()
        d = torch.load(path, map_location="cpu")
        layer = d["moe_key"] + args.first_moe_layer
        x = d["x_heads"].to(dev)
        tp, ti = d["topk_probs"].to(dev), d["topk_indices"].to(dev)
        S, Hl, D = x.shape
        E = Hl * 256
        e0 = d["ep_rank"] * E
        pre = f"block.layers.{layer}.mlp.moe_mlp."
        W, small = {}, {}
        for name in EXPERT_NAMES + ("gate", "router.expert_bias_ema"):
            with safe_open(os.path.join(args.ckpt, wmap[pre + name]), framework="pt") as h:
                (W if name in EXPERT_NAMES else small)[name] = h.get_slice(pre + name)[e0 : e0 + E].to(dev)
        R = {"layer": layer, "call": d["call"], "x_shape": list(x.shape), "x_dtype": str(x.dtype), "x_rms": float(x.float().square().mean().sqrt()),
             "x_rms_per_head": [round(float(v), 4) for v in x.float().square().mean(dim=(0, 2)).sqrt()],
             "x_abs_max": float(x.float().abs().max())}
        # the dump belongs to this layer iff the layer's real router reproduces the dumped routing
        m = {q: _build_moe(q, Hl, dev) for q in ("fp8", "nvfp4")}
        for mod in m.values():
            mod.gate.copy_(small["gate"])
            mod.router.expert_bias.copy_(small["router.expert_bias_ema"])
            for name in EXPERT_NAMES:
                mod.load_expert_weight_(name, W[name])
        tp2, ti2 = m["nvfp4"]._route(x)
        R["routing_reproduced_by_this_layers_router"] = {
            "indices_equal_frac": float((ti2 == ti).float().mean()),
            "probs_max_abs_diff": float((tp2.float() - tp.float()).abs().max())}
        gid, pr, eo = flash_mh_moe_global_sort(topk_probs=tp, topk_indices=ti, num_experts=256)
        cnt = (eo[1:] - eo[:-1]).double()
        R["routing"] = {"pairs": int(gid.numel()), "experts_used": int((cnt > 0).sum()), "of": E, "max_load": int(cnt.max()),
                        "median_load": float(cnt.median()), "prob_mean": float(pr.mean())}
        y_ref = _moe_reference(x, gid, pr, eo, 256, W)
        R["ref_out_rms"] = float(y_ref.double().square().mean().sqrt())

        def score(w):
            y = _moe_reference(x, gid, pr, eo, 256, w)
            yd, rd = y.double(), y_ref.double()
            tok = ((yd - rd).square().sum(-1) / rd.square().sum(-1).clamp_min(1e-300)).sqrt()
            return {"rel_l2": _rel(y, y_ref), "cosine": float((yd * rd).sum() / (yd.norm() * rd.norm())),
                    "per_head": [round(_rel(y[:, h], y_ref[:, h]), 5) for h in range(Hl)],
                    "per_token_head": _quantiles(tok)}

        R["out"] = {}
        for q in ("fp8", "nvfp4"):
            wq = {n: m[q]._expert_weight(n) for n in EXPERT_NAMES}
            R["out"][f"{q}_model_path" if q == "nvfp4" else "fp8_fork"] = score(wq)
            y_k = flash_mh_moe_fwd(x=x, gather_ids=gid, probs=pr, expert_offsets=eo, **wq).float()
            R["out"][f"{q}_triton_kernel_vs_bf16_fp32_reference"] = {"rel_l2": _rel(y_k, y_ref)}
            if q == "nvfp4":
                for only in EXPERT_NAMES:
                    R["out"][f"nvfp4_only_{only}"] = {"rel_l2": _rel(_moe_reference(x, gid, pr, eo, 256, {n: (wq[n] if n == only else W[n]) for n in EXPERT_NAMES}), y_ref)}
            del wq
        y_k = flash_mh_moe_fwd(x=x, gather_ids=gid, probs=pr, expert_offsets=eo, **W).float()
        R["out"]["bf16_triton_kernel_vs_bf16_fp32_reference"] = {"rel_l2": _rel(y_k, y_ref)}
        wq = {}
        for n in EXPERT_NAMES:
            parts = []
            for c0 in range(0, E, 128):
                codes, bcode, sc = nvfp4_quantize_experts(W[n][c0 : c0 + 128], block_scale="mse")
                parts.append(nvfp4_dequant_experts(*pack_device_layout(codes, bcode), sc))
            wq[n] = torch.cat(parts)
        R["out"]["nvfp4_mse_block_scales"] = score(wq)
        del wq, m, W, x, y_ref
        torch.cuda.empty_cache()
        R["seconds"] = time.time() - t0
        o = R["out"]
        print(f"layer {layer}: x rms {R['x_rms']:.3f} experts used {R['routing']['experts_used']}/{E} route ok {R['routing_reproduced_by_this_layers_router']['indices_equal_frac']:.4f} | "
              f"fp8 {o['fp8_fork']['rel_l2']:.4f} nvfp4 {o['nvfp4_model_path']['rel_l2']:.4f} nvfp4_mse {o['nvfp4_mse_block_scales']['rel_l2']:.4f} | "
              f"only gate/up/down {o['nvfp4_only_W_gate']['rel_l2']:.4f}/{o['nvfp4_only_W_up']['rel_l2']:.4f}/{o['nvfp4_only_W_down']['rel_l2']:.4f} | "
              f"kernel bf16 {o['bf16_triton_kernel_vs_bf16_fp32_reference']['rel_l2']:.4f} nvfp4 {o['nvfp4_triton_kernel_vs_bf16_fp32_reference']['rel_l2']:.4f} [{R['seconds']:.0f}s]", flush=True)
        res["dumps"][os.path.basename(path)] = R
    return res


def cmd_filecheck(args) -> dict:
    """Pre-quantised checkpoint vs quantise-at-load with the same block-scale rule: for each
    layer and each EP rank's half, the model's stored codes/scales and its dequantised bf16
    weights must be identical.  Also checks that non-expert tensors are byte-identical."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    torch = T()
    from safetensors import safe_open

    dev = torch.device("cuda")
    manifest = json.load(open(os.path.join(args.nvfp4, "nvfp4_manifest.json")))
    rule = manifest["quantiser"]["block_scale_rule"]
    src_map = json.load(open(os.path.join(args.ckpt, "model.safetensors.index.json")))["weight_map"]
    dst_map = json.load(open(os.path.join(args.nvfp4, "model.safetensors.index.json")))["weight_map"]
    res = {"block_scale_rule": rule, "layers": {}}
    os.environ["MAGI2_NVFP4_BLOCK_SCALE"] = rule
    ok_all = True
    for layer in [int(v) for v in args.layers.split(",")]:
        L = {}
        for rank in (0, 1):
            m_load = _build_moe("nvfp4", 6, dev)
            m_file = _build_moe("nvfp4", 6, dev)
            for name in EXPERT_NAMES:
                key = f"block.layers.{layer}.mlp.moe_mlp.{name}"
                with safe_open(os.path.join(args.ckpt, src_map[key]), framework="pt") as h:
                    m_load.load_expert_weight_(name, h.get_slice(key)[rank * 1536 : (rank + 1) * 1536].to(dev))
                with safe_open(os.path.join(args.nvfp4, dst_map[key + ".weight"]), framework="pt") as h:
                    parts = [h.get_slice(key + sfx)[rank * 1536 : (rank + 1) * 1536] for sfx in (".weight", ".weight_scale", ".weight_scale_2")]
                    cq = json.loads(bytes(h.get_tensor(key + ".comfy_quant").tolist()).decode())
                m_file.load_expert_nvfp4_(name, *parts)
                same = (torch.equal(getattr(m_load, name), getattr(m_file, name))
                        and torch.equal(getattr(m_load, name + "_bscale"), getattr(m_file, name + "_bscale"))
                        and torch.equal(getattr(m_load, name + "_scale"), getattr(m_file, name + "_scale")))
                same_deq = torch.equal(m_load._expert_weight(name), m_file._expert_weight(name))
                L[f"rank{rank}.{name}"] = {"stored_identical": bool(same), "dequant_identical": bool(same_deq), "comfy_quant": cq}
                ok_all &= bool(same and same_deq and cq == {"format": "nvfp4", "num_experts": 3072})
            del m_load, m_file
        # router tensors of this layer: unchanged copy
        for name in ("gate", "router.expert_bias", "router.expert_bias_ema"):
            key = f"block.layers.{layer}.mlp.moe_mlp.{name}"
            with safe_open(os.path.join(args.ckpt, src_map[key]), framework="pt") as h1, safe_open(os.path.join(args.nvfp4, dst_map[key]), framework="pt") as h2:
                a, b = h1.get_tensor(key), h2.get_tensor(key)
                eq = a.dtype == b.dtype and torch.equal(a, b)
            L[name + "_unchanged"] = bool(eq)
            ok_all &= bool(eq)
        res["layers"][str(layer)] = L
        print(f"layer {layer}: " + " ".join(f"{k}={'ok' if (v is True or (isinstance(v, dict) and v['stored_identical'] and v['dequant_identical'])) else 'FAIL'}" for k, v in L.items()), flush=True)
    if args.all_other_tensors:
        n = bad = 0
        for key, shard in src_map.items():
            if key.endswith(tuple("moe_mlp." + e for e in EXPERT_NAMES)):
                continue
            with safe_open(os.path.join(args.ckpt, shard), framework="pt") as h1, safe_open(os.path.join(args.nvfp4, dst_map[key]), framework="pt") as h2:
                a, b = h1.get_tensor(key), h2.get_tensor(key)
            n += 1
            bad += not (a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b))
        res["non_expert_tensors"] = {"compared": n, "different": bad}
        ok_all &= bad == 0
        print("non-expert tensors:", res["non_expert_tensors"])
    res["all_identical"] = bool(ok_all)
    print("ALL IDENTICAL:", ok_all)
    return res


def cmd_streamcheck(args) -> dict:
    """The production loader itself (stream_load_magi2_model_), once quantising at load from
    the bf16 checkpoint and once reading the pre-quantised one, as each rank of an ep_size-2
    run would: every parameter and buffer of the MoE modules must come out identical."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    torch = T()
    import types

    from inference.infra.checkpoint import magi2_checkpointing as ckpting
    from inference.infra.distributed import psm

    dev = torch.device("cuda")
    rule = json.load(open(os.path.join(args.nvfp4, "nvfp4_manifest.json")))["quantiser"]["block_scale_rule"]
    layers = [int(v) for v in args.layers.split(",")]

    def build():
        root = torch.nn.Module()
        root.block = torch.nn.Module()
        root.block.layers = torch.nn.ModuleDict()
        for layer in layers:
            holder = torch.nn.Module()
            holder.mlp = torch.nn.Module()
            holder.mlp.moe_mlp = _build_moe("nvfp4", 6, dev)
            root.block.layers[str(layer)] = holder
        return root

    def tensors(model):
        out = dict(model.state_dict())
        out.update({k: v for k, v in model.named_buffers()})  # includes the non-persistent NVFP4 scales
        return out

    res = {"block_scale_rule": rule, "ranks": {}}
    ok_all = True
    orig = (psm.get_world_size, psm.get_local_rank)
    try:
        for rank in (0, 1):
            psm.get_world_size = lambda name=None, _o=orig[0]: 2 if name == "ep" else _o(name)
            psm.get_local_rank = lambda name=None, _o=orig[1], _r=rank: _r if name == "ep" else _o(name)
            cfg = types.SimpleNamespace(load=args.ckpt)
            os.environ["MAGI2_NVFP4_BLOCK_SCALE"] = rule
            os.environ.pop("MAGI2_NVFP4_CKPT", None)
            a = build()
            t0 = time.time()
            ckpting.stream_load_magi2_model_(a, cfg)
            t_load = time.time() - t0
            os.environ["MAGI2_NVFP4_CKPT"] = args.nvfp4_root
            b = build()
            t0 = time.time()
            ckpting.stream_load_magi2_model_(b, cfg)
            t_file = time.time() - t0
            ta, tb = tensors(a), tensors(b)
            diff = [k for k in ta if not torch.equal(ta[k], tb[k])]
            nonzero = all(bool(v.any()) for k, v in tb.items())
            # the 1080p flow: release, restore, re-stream only the experts from the file
            before = {k: v.clone() for k, v in tb.items() if "W_" in k}
            freed = ckpting.release_preview_experts_(b)
            b._magi2_engine_config = cfg
            reloaded = ckpting.reload_preview_experts_(b, cfg)
            tb2 = tensors(b)
            diff_reload = [k for k in before if not torch.equal(before[k], tb2[k])]
            R = {"tensors_compared": len(ta), "different": diff, "all_nonzero": nonzero, "seconds_quantise_at_load": round(t_load, 2),
                 "seconds_from_file": round(t_file, 2), "release_freed_gib": freed / 2**30, "reloaded": bool(reloaded),
                 "different_after_release_reload": diff_reload}
            ok_all &= not diff and not diff_reload and nonzero and bool(reloaded)
            res["ranks"][str(rank)] = R
            print(f"rank {rank}: {R}", flush=True)
            del a, b
            torch.cuda.empty_cache()
    finally:
        psm.get_world_size, psm.get_local_rank = orig
        os.environ.pop("MAGI2_NVFP4_CKPT", None)
    res["all_identical"] = bool(ok_all)
    print("ALL IDENTICAL:", ok_all)
    return res


# ═══════════════════════════════════════════════════════════════════════════
#  size
# ═══════════════════════════════════════════════════════════════════════════


def cmd_size(args) -> dict:
    a = json.load(open(args.anatomy))
    GiB = 2**30
    cats = a["categories"]
    exp_elems = cats["experts"]["params"]
    n_exp_tensors = cats["experts"]["tensors"]
    pats = {p["pattern"].split(".")[-1]: p for p in a["patterns"] if p["category"] == "experts"}
    E = pats["W_gate"]["shape"][0]
    rows_per_expert = {"W_gate": pats["W_gate"]["shape"][2], "W_up": pats["W_up"]["shape"][2], "W_down": pats["W_down"]["shape"][2]}
    n_layers = len(a["moe_layers"])
    codes = exp_elems // 2
    bscales = exp_elems // 16
    scales = {
        "global": 4 * n_exp_tensors,
        "per_expert": 4 * n_exp_tensors * E,
        "per_row": 4 * n_layers * E * sum(rows_per_expert.values()),
    }
    router = cats["moe_router"]["bytes"]  # gate + 2 bias vectors, fp32, EP-sharded
    other_stored = cats["other"]["bytes"]
    other_bf16 = cats["other"]["params"] * 2
    fp8_scales = 4 * n_layers * E * sum(rows_per_expert.values())  # fork: per (expert, out) fp32
    out = {"expert_elements": exp_elems, "E": E, "moe_layers": n_layers, "bytes": {}, "GiB": {}}
    b = out["bytes"]
    b["experts_bf16"] = exp_elems * 2
    b["experts_fp8_fork"] = exp_elems + fp8_scales
    b["experts_nvfp4_codes"] = codes
    b["experts_nvfp4_block_scales"] = bscales
    for k, v in scales.items():
        b[f"experts_nvfp4_scales_{k}"] = v
        b[f"experts_nvfp4_total_{k}"] = codes + bscales + v
    b["moe_router_fp32_as_stored"] = router
    b["other_as_stored"] = other_stored
    b["other_all_bf16"] = other_bf16
    rest = router + other_stored  # what the fork keeps resident today (dtypes as stored)
    for scheme, exp_bytes in (("bf16", b["experts_bf16"]), ("fp8_fork", b["experts_fp8_fork"]),
                              ("nvfp4_global", b["experts_nvfp4_total_global"]),
                              ("nvfp4_per_expert", b["experts_nvfp4_total_per_expert"]),
                              ("nvfp4_per_row", b["experts_nvfp4_total_per_row"])):
        b[f"model_{scheme}_ep1_one_gpu"] = exp_bytes + rest
        b[f"model_{scheme}_ep1_one_gpu_other_bf16"] = exp_bytes + router + other_bf16
        b[f"model_{scheme}_ep2_per_gpu"] = exp_bytes // 2 + router // 2 + other_stored
        b[f"model_{scheme}_ep2_per_gpu_other_bf16"] = exp_bytes // 2 + router // 2 + other_bf16
    # one layer's transient bf16 copies (what the current bf16 kernel needs per forward)
    per_layer_elems = exp_elems // n_layers
    b["one_layer_bf16_ep1"] = per_layer_elems * 2
    b["one_layer_bf16_ep2"] = per_layer_elems
    out["GiB"] = {k: round(v / GiB, 3) for k, v in b.items()}
    out["GB"] = {k: round(v / 1e9, 3) for k, v in b.items()}
    for k in b:
        print(f"{k:45s} {b[k]:>16,} B  {out['GiB'][k]:9.3f} GiB  {out['GB'][k]:9.3f} GB")
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  dequant: NVFP4 -> bf16 on the GPU
# ═══════════════════════════════════════════════════════════════════════════


def _time_gpu(fn, warmup=3, calls=10):
    torch = T()
    for _ in range(warmup):
        out = fn()
        del out
    torch.cuda.synchronize()
    rest = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(calls):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
        del out
    peak = torch.cuda.max_memory_allocated()
    ts.sort()
    return {"median_ms": ts[len(ts) // 2], "min_ms": ts[0], "max_ms": ts[-1], "transient_peak_gib": (peak - rest) / 2**30, "calls": calls}


def cmd_dequant(args) -> dict:
    os.environ["MAGI2_MOE_FP8"] = "1"
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    torch = T()
    import triton
    import triton.language as tl
    from safetensors import safe_open

    from inference.model.magi2_preview import CoreMultiHeadMoE, CoreMultiHeadMoEConfig

    dev = torch.device("cuda")
    wmap = json.load(open(os.path.join(args.ckpt, "model.safetensors.index.json")))["weight_map"]
    pre = f"block.layers.{args.layer}.mlp.moe_mlp."
    E = args.experts
    res = {"layer": args.layer, "experts": E, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "triton": triton.__version__, "tensors": {}}

    cfg = CoreMultiHeadMoEConfig(hidden_size=(E // 256) * 256, num_heads=E // 256, num_experts=256, top_k=6,
                                 expert_intermediate_size=1280, num_layers=40, params_dtype=torch.bfloat16,
                                 score_func="sigmoid", route_norm=True, route_scale=4.9)
    module = CoreMultiHeadMoE(cfg).to(dev).requires_grad_(False)

    # ---- Triton kernels ---------------------------------------------------
    @triton.jit
    def _deq_kernel(q_ptr, bs_ptr, s_ptr, out_ptr, n_bytes, bytes_per_scale_row: tl.constexpr, ROWS: tl.constexpr,
                    COLS: tl.constexpr, TRANSPOSE: tl.constexpr, TILE: tl.constexpr):
        # q: uint8 [E, ROWS, COLS/2] (even column in the high nibble); bs: e4m3 [E, ROWS, COLS/16] natural order
        # s: fp32 per-tensor scale, one per `bytes_per_scale_row` packed bytes; out: bf16 [E, ROWS, COLS] or
        # [E, COLS, ROWS] when TRANSPOSE (the fork kernel's [E, in, out] layout)
        offs = tl.program_id(0) * TILE + tl.arange(0, TILE)
        mask = offs < n_bytes
        b = tl.load(q_ptr + offs, mask=mask, other=0).to(tl.int32)
        bscale = tl.load(bs_ptr + offs // 8, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(s_ptr + offs // bytes_per_scale_row, mask=mask, other=0.0)
        total = bscale * scale
        hi = b >> 4
        lo = b & 15
        # E2M1 decode: e = bits 2..1, m = bit 0; e == 0 -> 0.5*m, else (1 + 0.5*m) * 2^(e-1)
        e_hi = (hi >> 1) & 3
        m_hi = (hi & 1).to(tl.float32)
        v_hi = tl.where(e_hi == 0, 0.5 * m_hi, (1.0 + 0.5 * m_hi) * (1 << e_hi).to(tl.float32) * 0.5)
        v_hi = tl.where((hi & 8) != 0, -v_hi, v_hi)
        e_lo = (lo >> 1) & 3
        m_lo = (lo & 1).to(tl.float32)
        v_lo = tl.where(e_lo == 0, 0.5 * m_lo, (1.0 + 0.5 * m_lo) * (1 << e_lo).to(tl.float32) * 0.5)
        v_lo = tl.where((lo & 8) != 0, -v_lo, v_lo)
        if TRANSPOSE:
            half = COLS // 2
            e = offs // (ROWS * half)
            r = (offs // half) % ROWS
            c = (offs % half) * 2
            o = e.to(tl.int64) * (ROWS * COLS) + c * ROWS + r
            tl.store(out_ptr + o, (v_hi * total).to(tl.bfloat16), mask=mask)
            tl.store(out_ptr + o + ROWS, (v_lo * total).to(tl.bfloat16), mask=mask)
        else:
            o = offs.to(tl.int64) * 2
            tl.store(out_ptr + o, (v_hi * total).to(tl.bfloat16), mask=mask)
            tl.store(out_ptr + o + 1, (v_lo * total).to(tl.bfloat16), mask=mask)

    def triton_deq(q, bs, s, transpose, tile=1024):
        n, rows, half = q.shape
        out = torch.empty((n, half * 2, rows) if transpose else (n, rows, half * 2), dtype=torch.bfloat16, device=q.device)
        nb = q.numel()
        _deq_kernel[(triton.cdiv(nb, tile),)](q, bs, s, out, nb, bytes_per_scale_row=q.numel() // s.numel(), ROWS=rows,
                                              COLS=half * 2, TRANSPOSE=transpose, TILE=tile)
        return out

    # ---- plain PyTorch ------------------------------------------------------
    lut = e2m1_lut(dev, torch.bfloat16)
    lut256 = torch.stack([lut[torch.arange(256, device=dev) >> 4], lut[torch.arange(256, device=dev) & 15]], dim=-1)  # [256, 2]

    def torch_deq_lut256(q, bs, s):
        n, rows, half = q.shape
        v = torch.nn.functional.embedding(q.int(), lut256)  # [n, rows, half, 2] bf16
        v = v.view(n, rows, half // 8, 16)
        total = (bs.to(torch.float32) * s).to(torch.bfloat16)
        return v.mul_(total.unsqueeze(-1)).view(n, rows, half * 2)

    def torch_deq_nibbles(q, bs, s):
        n, rows, half = q.shape
        out = torch.empty((n, rows, half, 2), dtype=torch.bfloat16, device=q.device)
        out[..., 0] = lut[(q >> 4).int()]
        out[..., 1] = lut[(q & 15).int()]
        total = (bs.to(torch.float32) * s).to(torch.bfloat16)
        return out.view(n, rows, half // 8, 16).mul_(total.unsqueeze(-1)).view(n, rows, half * 2)

    def torch_deq_chunked(q, bs, s, chunk=128):
        n, rows, half = q.shape
        out = torch.empty((n, rows, half * 2), dtype=torch.bfloat16, device=q.device)
        for e0 in range(0, n, chunk):
            out[e0 : e0 + chunk] = torch_deq_lut256(q[e0 : e0 + chunk], bs[e0 : e0 + chunk], s[e0 : e0 + chunk])
        return out

    for name in EXPERT_NAMES:
        with safe_open(os.path.join(args.ckpt, wmap[pre + name]), framework="pt") as h:
            W = h.get_slice(pre + name)[:E].to(dev)  # bf16 [E, in, out]
        # quantise: per-expert scale, amax block scales (the comfy rule per expert matrix)
        x = W.float().transpose(1, 2).contiguous()
        n, rows, cols = x.shape
        q = torch.empty((n, rows, cols // 2), dtype=torch.uint8, device=dev)
        bs = torch.empty((n, rows, cols // 16), dtype=torch.uint8, device=dev)
        s = default_scale(x.abs().amax(dim=(1, 2))).reshape(n, 1, 1)
        for e0 in range(0, n, 128):
            xb = x[e0 : e0 + 128].view(-1, rows, cols // 16, 16)
            bc = nvfp4_amax_block_codes(xb, s[e0 : e0 + 128])
            q[e0 : e0 + 128] = pack_nibbles(nvfp4_codes(xb, s[e0 : e0 + 128], bc).view(-1, rows, cols))
            bs[e0 : e0 + 128] = bc.to(torch.uint8)
        bs = bs.view(torch.float8_e4m3fn)
        exact = torch.cat([nvfp4_values(unpack_nibbles(q[e0 : e0 + 128]).view(-1, rows, cols // 16, 16), s[e0 : e0 + 128],
                                        bs[e0 : e0 + 128].view(torch.uint8).long()).view(-1, rows, cols).to(torch.bfloat16)
                           for e0 in range(0, n, 128)])  # round_bf16(value * (s*b)) with fp32 maths
        del x
        module.load_expert_weight_(name, W)
        torch.cuda.empty_cache()
        R = {"shape_E_in_out": list(W.shape), "nvfp4_bytes": q.numel() + bs.numel() + s.numel() * 4, "fp8_bytes": W.numel() + rows * n * 4,
             "bf16_bytes": W.numel() * 2}
        s_flat = s.reshape(-1).contiguous()
        runs = {
            "fp8_fork__expert_weight": lambda: module._expert_weight(name),
            "nvfp4_torch_lut256_[E,out,in]": lambda: torch_deq_lut256(q, bs, s),
            "nvfp4_torch_nibbles_[E,out,in]": lambda: torch_deq_nibbles(q, bs, s),
            "nvfp4_torch_lut256_chunk128_[E,out,in]": lambda: torch_deq_chunked(q, bs, s),
            "nvfp4_torch_lut256_then_transpose_copy_[E,in,out]": lambda: torch_deq_lut256(q, bs, s).transpose(1, 2).contiguous(),
            "nvfp4_triton_[E,out,in]": lambda: triton_deq(q, bs, s_flat, False),
            "nvfp4_triton_transposed_[E,in,out]": lambda: triton_deq(q, bs, s_flat, True),
        }
        for label, fn in runs.items():
            try:
                out = fn()
                if label.startswith("nvfp4"):
                    ref = exact.transpose(1, 2) if out.shape != exact.shape else exact
                    neq = int((out != ref).sum())
                    maxrel = float(((out.float() - ref.float()).abs() / ref.float().abs().clamp_min(1e-30)).max())
                else:
                    neq, maxrel = None, None
                del out
                r = _time_gpu(fn, calls=args.calls)
                r["elements_differing_from_fp32_exact_rounded_to_bf16"] = neq
                r["max_rel_diff"] = maxrel
            except Exception as exc:  # noqa: BLE001
                r = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            R[label] = r
            print(f"{name} {label:52s} {r}", flush=True)
        res["tensors"][name] = R
        del W, q, bs, s, exact
        torch.cuda.empty_cache()
    return res


# ═══════════════════════════════════════════════════════════════════════════
#  caps: Triton FP4 support
# ═══════════════════════════════════════════════════════════════════════════


def cmd_caps(args) -> dict:
    torch = T()
    import triton
    import triton.language as tl

    res = {"torch": torch.__version__, "triton": triton.__version__, "triton_path": os.path.dirname(triton.__file__)}
    res["tl_names_fp4_like"] = sorted(n for n in dir(tl) if re.search(r"fp4|float4|e2m1|float8|fp8|e4m3|e5m2|e8m0", n, re.I))
    res["torch_dtypes_fp4_like"] = sorted(n for n in dir(torch) if re.search(r"float4|e2m1|float8", n))
    # grep the installed triton python sources
    hits = {}
    for root, _, files in os.walk(res["triton_path"]):
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(root, f)
                try:
                    txt = open(p, errors="ignore").read()
                except OSError:
                    continue
                for m in re.finditer(r"(?i)e2m1|fp4|float4|nvfp4|mxfp", txt):
                    hits.setdefault(os.path.relpath(p, res["triton_path"]), set()).add(m.group(0))
    res["python_source_hits"] = {k: sorted(v) for k, v in hits.items()}
    # binary strings in libtriton
    so = glob.glob(os.path.join(res["triton_path"], "_C", "libtriton*.so"))
    res["libtriton"] = so
    if so:
        data = open(so[0], "rb").read()
        res["libtriton_strings"] = {s: data.count(s.encode()) for s in ("e2m1", "E2M1", "fp4", "f8E4M3", "e4m3", "Float8E4M3FN", "Float4E2M1")}
    res["tl_dot_doc"] = (tl.dot.__doc__ or "")[:1500]
    if args.gpu and torch.cuda.is_available():
        res["gpu"] = torch.cuda.get_device_name(0)
        res["capability"] = list(torch.cuda.get_device_capability(0))

        # 1. inline PTX e2m1 -> f16 (the instruction comfy_kitchen's Triton backend uses)
        @triton.jit
        def _e2m1_kernel(q_ptr, out_ptr, TILE: tl.constexpr):
            offs = tl.arange(0, TILE)
            b = tl.load(q_ptr + offs).to(tl.uint32)
            packed = tl.inline_asm_elementwise(
                asm="""
                {
                    .reg .b8 byte0, byte1, byte2, byte3;
                    mov.b32 {byte0, byte1, byte2, byte3}, $1;
                    cvt.rn.f16x2.e2m1x2 $0, byte0;
                }
                """,
                constraints="=r,r", args=[b], dtype=tl.uint32, is_pure=True, pack=1)
            lo = (packed & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            hi = (packed >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            tl.store(out_ptr + offs * 2, hi)
            tl.store(out_ptr + offs * 2 + 1, lo)

        try:
            q = torch.arange(256, dtype=torch.uint8, device="cuda")
            out = torch.zeros(512, dtype=torch.float32, device="cuda")
            _e2m1_kernel[(1,)](q, out, TILE=256)
            torch.cuda.synchronize()
            want = e2m1_lut("cuda")[unpack_nibbles(q).long()]
            res["inline_ptx_cvt_e2m1x2"] = {"compiled_and_ran": True, "matches_lut_hi_first": bool(torch.equal(out, want))}
        except Exception as exc:  # noqa: BLE001
            res["inline_ptx_cvt_e2m1x2"] = {"compiled_and_ran": False, "error": f"{type(exc).__name__}: {str(exc)[:600]}"}

        # 2. tl.dot with uint8 (packed fp4) / fp8 operands
        def try_dot(dtype_a, dtype_b, label):
            @triton.jit
            def _dot_kernel(a_ptr, b_ptr, c_ptr, N: tl.constexpr):
                i = tl.arange(0, N)
                a = tl.load(a_ptr + i[:, None] * N + i[None, :])
                b = tl.load(b_ptr + i[:, None] * N + i[None, :])
                c = tl.dot(a, b)
                tl.store(c_ptr + i[:, None] * N + i[None, :], c.to(tl.float32))

            try:
                a = torch.zeros(32, 32, device="cuda", dtype=dtype_a)
                b = torch.zeros(32, 32, device="cuda", dtype=dtype_b)
                c = torch.zeros(32, 32, device="cuda", dtype=torch.float32)
                _dot_kernel[(1,)](a, b, c, N=32)
                torch.cuda.synchronize()
                res[label] = {"compiled_and_ran": True}
            except Exception as exc:  # noqa: BLE001
                res[label] = {"compiled_and_ran": False, "error": f"{type(exc).__name__}: {str(exc)[:400]}"}

        try_dot(torch.float8_e4m3fn, torch.float8_e4m3fn, "tl_dot_fp8e4m3_x_fp8e4m3")
        try_dot(torch.bfloat16, torch.float8_e4m3fn, "tl_dot_bf16_x_fp8e4m3")
        # 3. tl.dot_scaled (OCP MX formats: e2m1 packed LOW nibble first, e8m0 scale per 32) -- not NVFP4
        res["has_tl_dot_scaled"] = hasattr(tl, "dot_scaled")
        if hasattr(tl, "dot_scaled"):
            @triton.jit
            def _dot_scaled_kernel(a_ptr, b_ptr, bs_ptr, c_ptr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
                a = tl.load(a_ptr + tl.arange(0, M)[:, None] * K + tl.arange(0, K)[None, :])
                b = tl.load(b_ptr + tl.arange(0, K // 2)[:, None] * N + tl.arange(0, N)[None, :])
                bs = tl.load(bs_ptr + tl.arange(0, N)[:, None] * (K // 32) + tl.arange(0, K // 32)[None, :])
                c = tl.dot_scaled(a, None, "bf16", b, bs, "e2m1")
                tl.store(c_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], c)

            try:
                M, K, N = 32, 64, 32
                g = torch.Generator(device="cuda").manual_seed(0)
                a = torch.randn(M, K, device="cuda", generator=g).to(torch.bfloat16)
                codes = torch.randint(0, 16, (K, N), device="cuda", generator=g, dtype=torch.uint8)
                bq = codes[0::2] | (codes[1::2] << 4)  # K-packed, first element in the low nibble
                bs = torch.randint(120, 130, (N, K // 32), device="cuda", generator=g, dtype=torch.uint8)  # e8m0
                c = torch.zeros(M, N, device="cuda", dtype=torch.float32)
                _dot_scaled_kernel[(1,)](a, bq, bs, c, M=M, K=K, N=N)
                torch.cuda.synchronize()
                bv = e2m1_lut("cuda")[codes.long()] * (2.0 ** (bs.float() - 127)).T.repeat_interleave(32, dim=0)
                want = a.float() @ bv
                res["tl_dot_scaled_bf16_x_e2m1"] = {"compiled_and_ran": True, "max_rel_err_vs_fp32": float(((c - want).abs().max() / want.abs().max()))}
            except Exception as exc:  # noqa: BLE001
                res["tl_dot_scaled_bf16_x_e2m1"] = {"compiled_and_ran": False, "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
        if hasattr(torch, "float4_e2m1fn_x2"):
            try_dot(torch.float4_e2m1fn_x2, torch.float4_e2m1fn_x2, "tl_dot_float4_e2m1fn_x2")
        else:
            res["tl_dot_float4_e2m1fn_x2"] = {"compiled_and_ran": False, "error": "torch has no float4_e2m1fn_x2 dtype"}
    for k, v in res.items():
        print(f"{k}: {v}")
    return res


# ═══════════════════════════════════════════════════════════════════════════


def cmd_prefetch(args) -> dict:
    """Exercise double-buffered expert staging on synthetic NVFP4 banks."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    os.environ["MAGI2_MOE_QUANT"] = "nvfp4"
    os.environ["MAGI2_MOE_CPU_OFFLOAD"] = "1"
    os.environ["MAGI2_MOE_PREFETCH"] = "1"
    os.environ["MAGI2_MOE_OFFLOAD_PIN"] = "1" if args.pin else "0"
    os.environ["MAGI2_MOE_PREFETCH_LATE"] = "1" if args.late else "0"
    torch = T()
    from inference.flash_mh_moe.expert_prefetch import expert_prefetcher
    from inference.flash_mh_moe.nvfp4 import nvfp4_dequant_reference
    from inference.model.magi2_preview import CoreMultiHeadMoE, CoreMultiHeadMoEConfig

    modules = []
    references = {}
    torch.manual_seed(args.seed)
    for module_index in range(3):
        module = CoreMultiHeadMoE(CoreMultiHeadMoEConfig(
            hidden_size=32, num_heads=2, num_experts=4, top_k=2,
            expert_intermediate_size=32, num_layers=3, params_dtype=torch.bfloat16,
        ))
        modules.append(module)
        for name in EXPERT_NAMES:
            param = getattr(module, name)
            value = torch.randn(
                param.shape[0], param.shape[1], param.shape[2] * 2,
                dtype=torch.bfloat16, device="cuda",
            )
            module.load_expert_weight_(name, value)
            references[(module._moe_key, name)] = nvfp4_dequant_reference(
                getattr(module, name), getattr(module, f"{name}_bscale"), getattr(module, f"{name}_scale")
            )
    torch.cuda.synchronize()
    max_staged = 0
    pending = []
    for _pass in range(2):
        for index, module in enumerate(modules):
            next_module = modules[index + 1] if index + 1 < len(modules) else None
            expert_prefetcher.begin(module, next_module)
            max_staged = max(max_staged, len(expert_prefetcher.staged))
            for name in EXPERT_NAMES:
                actual = module._expert_weight(name)
                pending.append((module._moe_key, name, actual))
            expert_prefetcher.end(module, next_module)
    torch.cuda.synchronize()
    for key, name, actual in pending:
        if not torch.equal(actual.cpu(), references[(key, name)]):
            raise AssertionError(f"Prefetch mismatch: module {key}, {name}")
    result = {
        "passes": 2,
        "modules": 3,
        "tensors_compared": 18,
        "bit_exact": True,
        "max_staged_layers": max_staged,
        "prefetch_hits": expert_prefetcher.hits,
        "on_demand_misses": expert_prefetcher.misses,
        "pinned": bool(args.pin),
        "late": bool(args.late),
    }
    assert max_staged <= 2
    assert expert_prefetcher.hits == 4 and expert_prefetcher.misses == 2
    print(json.dumps(result))
    return result


# ═══════════════════════════════════════════════════════════════════════════


def cmd_routes(args) -> dict:
    """Summarize expert coverage and hot-set skew from MAGI2_MOE_DUMP_DIR files."""
    torch = T()
    paths = sorted(glob.glob(os.path.join(args.dump_dir, "moe_key*_call*.pt")))
    if not paths:
        raise FileNotFoundError(f"No moe_key*_call*.pt files in {args.dump_dir}")
    layers = []
    observations = {}
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        indices = payload["topk_indices"].long()
        if indices.ndim != 3:
            raise ValueError(f"{path}: expected [heads, tokens, topk], got {tuple(indices.shape)}")
        heads, tokens, topk = indices.shape
        expert_ids = indices + torch.arange(heads).view(heads, 1, 1) * args.num_experts
        counts = torch.bincount(
            expert_ids.reshape(-1), minlength=heads * args.num_experts
        ).view(heads, args.num_experts)
        flat_counts = counts.reshape(-1)
        used = flat_counts > 0
        descending = flat_counts.sort(descending=True).values.double()
        cumulative = descending.cumsum(0) / descending.sum()
        hot = {}
        for percent in (50, 80, 90, 95, 99):
            n = int(torch.searchsorted(cumulative, torch.tensor(percent / 100.0)).item()) + 1
            hot[f"experts_for_{percent}_percent_routes"] = min(n, len(descending))
        cache_coverage = {}
        hot_ids = {}
        for percent in (5, 10, 25, 50):
            n = max(1, len(descending) * percent // 100)
            ids = flat_counts.argsort(descending=True)[:n]
            hot_ids[percent] = ids
            cache_coverage[f"hottest_{percent}_percent_experts_route_fraction"] = float(
                flat_counts[ids].double().sum() / flat_counts.sum()
            )
        observations.setdefault(int(payload["moe_key"]), []).append({
            "call": int(payload["call"]),
            "counts": flat_counts,
            "used": used,
            "hot_ids": hot_ids,
        })
        per_head = []
        for head, head_counts in enumerate(counts):
            head_used = head_counts > 0
            per_head.append({
                "head": head,
                "used_experts": int(head_used.sum()),
                "used_fraction": float(head_used.float().mean()),
                "routes_per_used_expert_mean": float(head_counts.sum() / head_used.sum()),
                "routes_per_expert_max": int(head_counts.max()),
            })
        used_counts = flat_counts[used]
        layers.append({
            "file": os.path.basename(path),
            "moe_key": int(payload["moe_key"]),
            "call": int(payload["call"]),
            "heads": heads,
            "tokens_per_head": tokens,
            "topk": topk,
            "routes": int(flat_counts.sum()),
            "used_experts": int(used.sum()),
            "total_experts": int(flat_counts.numel()),
            "used_fraction": float(used.float().mean()),
            "unused_fraction": 1.0 - float(used.float().mean()),
            "routes_per_used_expert_mean": float(used_counts.double().mean()),
            "routes_per_used_expert_min": int(used_counts.min()),
            "routes_per_used_expert_max": int(used_counts.max()),
            "used_expert_nvfp4_gib": int(used.sum()) * 552972 / 2**30,
            "all_expert_nvfp4_gib": int(flat_counts.numel()) * 552972 / 2**30,
            **hot,
            **cache_coverage,
            "per_head": per_head,
        })
        print(
            f"moe {payload['moe_key']:02d}: {int(used.sum())}/{flat_counts.numel()} experts "
            f"({float(used.float().mean()):.1%}), "
            f"90% routes in {hot['experts_for_90_percent_routes']} experts, "
            f"hottest 10% cover {cache_coverage['hottest_10_percent_experts_route_fraction']:.1%} of routes"
        )
    temporal = []
    for moe_key, calls in sorted(observations.items()):
        calls.sort(key=lambda item: item["call"])
        for previous_index, previous in enumerate(calls):
            for current in calls[previous_index + 1:]:
                used_intersection = (previous["used"] & current["used"]).sum()
                used_union = (previous["used"] | current["used"]).sum()
                entry = {
                    "moe_key": moe_key,
                    "previous_call": previous["call"],
                    "call": current["call"],
                    "call_gap": current["call"] - previous["call"],
                    "used_expert_jaccard": float(used_intersection / used_union),
                }
                for percent, previous_ids in previous["hot_ids"].items():
                    current_ids = current["hot_ids"][percent]
                    intersection = torch.isin(previous_ids, current_ids).sum()
                    union = len(previous_ids) + len(current_ids) - intersection
                    entry[f"hottest_{percent}_percent_expert_jaccard"] = float(intersection / union)
                    entry[f"previous_hottest_{percent}_percent_route_coverage"] = float(
                        current["counts"][previous_ids].double().sum() / current["counts"].sum()
                    )
                temporal.append(entry)
                print(
                    f"moe {moe_key:02d} call {previous['call']} -> {current['call']}: "
                    f"used Jaccard {entry['used_expert_jaccard']:.1%}, "
                    f"previous hot 10% covers {entry['previous_hottest_10_percent_route_coverage']:.1%}"
                )
    return {
        "dump_dir": args.dump_dir,
        "num_experts_per_head": args.num_experts,
        "layers": layers,
        "temporal": temporal,
        "note": "Per-call hot sets are oracle sets. Temporal coverage measures how well an earlier call's fixed hot set would serve a later call.",
    }


# ═══════════════════════════════════════════════════════════════════════════


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--json", help="write the result as JSON here")
        return p

    p = common(sub.add_parser("anatomy"))
    p.add_argument("--ckpt", required=True)
    p = common(sub.add_parser("crosscheck"))
    p.add_argument("--ckpt", help="also check on real expert slices from this checkpoint dir")
    p.add_argument("--cuda", action="store_true", help="also compare with comfy_kitchen's CUDA backend (needs the GPU lock)")
    p = common(sub.add_parser("weights"))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--layers", default="2,3,10,19,28,36,37")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--chunk", type=int, default=128, help="experts per quantisation chunk")
    p.add_argument("--tokens", type=int, default=4096, help="token rows for the MoE output test")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-every", type=int, default=1, help="keep every n-th expert's error in the JSON")
    p.add_argument("--sensitivity-variant", default="nvfp4_expert_mse", help="variant for the one-tensor-at-a-time MoE test")
    p.add_argument("--bf16-feed", action="store_true", help="also evaluate nvfp4_expert_mse rounded to bf16")
    p = common(sub.add_parser("impl"))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--layers", default="19")
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--calls", type=int, default=10)
    p = common(sub.add_parser("realinputs"))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dump-dir", required=True)
    p.add_argument("--first-moe-layer", type=int, default=2, help="layer of MoE module 0 (creation order)")
    p = common(sub.add_parser("filecheck"))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--nvfp4", required=True, help="pre-quantised preview dir")
    p.add_argument("--layers", default="2,19,37")
    p.add_argument("--all-other-tensors", action="store_true")
    p = common(sub.add_parser("streamcheck"))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--nvfp4", required=True, help="pre-quantised preview dir")
    p.add_argument("--nvfp4-root", required=True, help="value for MAGI2_NVFP4_CKPT")
    p.add_argument("--layers", default="2,10,19,37")
    p = common(sub.add_parser("size"))
    p.add_argument("--anatomy", required=True)
    p = common(sub.add_parser("dequant"))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--layer", type=int, default=19)
    p.add_argument("--experts", type=int, default=1536)
    p.add_argument("--calls", type=int, default=10)
    p = common(sub.add_parser("pr24check"))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--pr24-dir", required=True, help="dir holding inference/flash_mh_moe/nvfp4_{pack,fake}.py from branch pr24")
    p = common(sub.add_parser("prefetch"))
    p.add_argument("--pin", action="store_true")
    p.add_argument("--late", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p = common(sub.add_parser("routes"))
    p.add_argument("--dump-dir", required=True)
    p.add_argument("--num-experts", type=int, default=256)
    p = common(sub.add_parser("caps"))
    p.add_argument("--gpu", action="store_true")
    args = ap.parse_args(argv)

    result = {"anatomy": cmd_anatomy, "crosscheck": cmd_crosscheck, "weights": cmd_weights, "size": cmd_size,
              "dequant": cmd_dequant, "caps": cmd_caps, "pr24check": cmd_pr24check, "impl": cmd_impl, "realinputs": cmd_realinputs, "filecheck": cmd_filecheck, "streamcheck": cmd_streamcheck, "routes": cmd_routes, "prefetch": cmd_prefetch}[args.cmd](args)
    result["argv"] = sys.argv[1:]
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
