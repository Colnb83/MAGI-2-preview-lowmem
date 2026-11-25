#!/usr/bin/env python3
"""Micro-benchmark of the MAGI-2-preview multi-head MoE path on ONE GPU.

A measuring tool only: it exercises the code the model runs today and changes
nothing in ``inference/``.  Random weights at the real shapes of one MoE layer
as seen by one GPU of the 2-GPU (cp=2, ep=2) setup.

What is measured (per tile configuration):
  * the Triton MoE kernel alone on bf16 weights (``flash_mh_moe_fwd``, i.e. the
    exact entry point ``CoreMultiHeadMoE._flash_forward`` calls): median ms per
    call and achieved TFLOP/s;
  * the FP8 -> bf16 conversion the model does on every forward
    (``CoreMultiHeadMoE._expert_weight`` for W_gate, W_up, W_down), using a
    real ``CoreMultiHeadMoE`` instance built with ``MAGI2_MOE_FP8=1`` and
    filled through ``load_expert_weight_`` (the production quantiser), plus
    the transient GPU memory it allocates;
  * numerical error: FP8-storage path vs. the unquantised bf16 path, and the
    Triton kernel vs. a plain fp32 PyTorch implementation of the same maths;
  * optionally a tile sweep driven through ``MAGI2_MOE_BLOCK_CONFIG`` /
    ``_select_block_config()`` (the model's own mechanism, no kernel copy);
  * optionally (``--probe-fp8-dot``) whether Triton can compile and run
    ``tl.dot`` with FP8 (e4m3) operands on this GPU, and what PTX it emits.

Default shapes (confirmed from the source, see notes/MOE_BENCH_REPORT.md):
  configs/magi2_preview.json: hidden 3072, moe num_heads 12, num_experts 256
  (per head), top_k 6, expert_intermediate_size 1280  ->  d_head 256.
  ep_size 2 -> 6 local heads, 6 * 256 = 1536 local (flattened) experts.
  540p / 10 s: 32 x 32 x 56 video latents + 250 audio + text tokens, batch 2
  (cond + uncond).  ep_dispatch hands every token of the batch to each GPU, so
  one GPU sees ~115.7k rows x 6 heads, i.e. ~4.17M (token, expert) pairs.

Run inside the sandai/magi-2-preview image, one GPU, under the GPU lock:

  flock /home/colin/FASTSTORE/magi2/gpu.lock docker run --rm --gpus '"device=0"' ... \
      python scripts/bench_moe_kernel.py --json output/bench/moe.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import statistics
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Callable

# The FP8 storage switch is read in CoreMultiHeadMoE.__init__; the bench needs
# the FP8 module, so force it on for this process (the model default is off,
# the launcher scripts/run_local_2gpu.sh sets it to 1).
os.environ["MAGI2_MOE_FP8"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

BLOCK_ENV = "MAGI2_MOE_BLOCK_CONFIG"
EXPERT_NAMES = ("W_gate", "W_up", "W_down")

# 540p / 10 s / batch 2 defaults -------------------------------------------
_VIDEO_TOKENS = 32 * 32 * 56  # latent T x H x W, patch 1
_AUDIO_TOKENS = 250  # 10 s * 25 latent fps
_TEXT_TOKENS = 256  # prompt dependent; 256 is the fake-encoder length
_ALIGN = 48  # preview_data_proxy._pad_for_ep_cp align_to
DEFAULT_TOKENS = (
    math.ceil(2 * (_VIDEO_TOKENS + _AUDIO_TOKENS + _TEXT_TOKENS) / _ALIGN) * _ALIGN
)  # 115728


# ═══════════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════════


def sync() -> None:
    torch.cuda.synchronize()


def time_calls(fn: Callable[[], object], warmup: int, calls: int) -> dict:
    """Median/min/p90 wall ms of ``fn`` with cuda sync around every call."""
    for _ in range(warmup):
        out = fn()
        del out
    sync()
    samples = []
    for _ in range(calls):
        sync()
        t0 = time.perf_counter()
        out = fn()
        sync()
        samples.append((time.perf_counter() - t0) * 1e3)
        del out
    samples.sort()
    return {
        "median_ms": statistics.median(samples),
        "min_ms": samples[0],
        "p90_ms": samples[min(len(samples) - 1, int(0.9 * len(samples)))],
        "mean_ms": statistics.fmean(samples),
        "calls": calls,
        "warmup": warmup,
    }


def rel_err(a: torch.Tensor, b: torch.Tensor) -> dict:
    """||a - b|| / ||b|| (Frobenius, fp64 accumulation) and max abs error."""
    a = a.reshape(-1, a.shape[-1])
    b = b.reshape(-1, b.shape[-1])
    num = torch.zeros((), dtype=torch.float64, device=a.device)
    den = torch.zeros((), dtype=torch.float64, device=a.device)
    max_abs = torch.zeros((), dtype=torch.float64, device=a.device)
    step = 1 << 16
    for i in range(0, a.shape[0], step):
        d = a[i : i + step].double() - b[i : i + step].double()
        num += (d * d).sum()
        den += (b[i : i + step].double() ** 2).sum()
        max_abs = torch.maximum(max_abs, d.abs().max())
    return {
        "rel_l2": float((num.sqrt() / den.sqrt().clamp_min(1e-300)).item()),
        "max_abs": float(max_abs.item()),
        "ref_rms": float((den / b.numel()).sqrt().item()),
    }


def first_line(exc: BaseException, limit: int = 300) -> str:
    text = f"{type(exc).__name__}: {exc}".strip()
    line = text.splitlines()[0] if text else type(exc).__name__
    return line[:limit]


def parse_block_config(text: str) -> tuple[int, int, int, int, int]:
    parts = [int(v) for v in text.split(",")]
    if len(parts) != 5:
        raise argparse.ArgumentTypeError(
            f"--block-config wants T,DH,DE,STAGES,WARPS, got {text!r}"
        )
    return tuple(parts)  # type: ignore[return-value]


# ═══════════════════════════════════════════════════════════════════════════
#  Inputs: a real CoreMultiHeadMoE (FP8 storage) + unquantised bf16 weights
# ═══════════════════════════════════════════════════════════════════════════


@dataclasses.dataclass
class BenchInputs:
    module: torch.nn.Module  # CoreMultiHeadMoE with fp8_experts=True
    weights_bf16: dict[str, torch.Tensor]  # the unquantised reference weights
    x: torch.Tensor  # (S, H, d_head) bf16, as after ep_dispatch
    gather_ids: torch.Tensor
    probs: torch.Tensor
    expert_offsets: torch.Tensor
    topk_probs: torch.Tensor
    topk_indices: torch.Tensor
    num_experts: int  # per head

    @property
    def pairs(self) -> int:
        return int(self.gather_ids.numel())

    def dequantised(self) -> dict[str, torch.Tensor]:
        """What the model feeds the kernel today (FP8 storage -> bf16)."""
        return {n: self.module._expert_weight(n) for n in EXPERT_NAMES}


def build_inputs(args: argparse.Namespace, device: torch.device) -> BenchInputs:
    from inference.flash_mh_moe import flash_mh_moe_global_sort
    from inference.model.magi2_preview import CoreMultiHeadMoE, CoreMultiHeadMoEConfig

    gen = torch.Generator(device=device).manual_seed(args.seed)
    # Without an initialised process group psm reports ep_size == 1, so a module
    # with num_heads == local heads has exactly the per-GPU parameter shapes.
    cfg = CoreMultiHeadMoEConfig(
        hidden_size=args.heads * args.d_head,
        num_heads=args.heads,
        num_experts=args.experts,
        top_k=args.top_k,
        expert_intermediate_size=args.d_expert,
        num_layers=40,
        params_dtype=torch.bfloat16,
        score_func="sigmoid",
        route_norm=True,
        route_scale=args.route_scale,
    )
    module = CoreMultiHeadMoE(cfg)
    assert module.fp8_experts, "MAGI2_MOE_FP8 was not picked up by CoreMultiHeadMoE"
    assert module.ep_size == 1 and module.local_num_heads == args.heads
    module = module.to(device).requires_grad_(False)

    flat = args.heads * args.experts
    weights: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name in EXPERT_NAMES:
            shape = (
                (flat, args.d_expert, args.d_head)
                if name == "W_down"
                else (flat, args.d_head, args.d_expert)
            )
            std = args.weight_std_scale / math.sqrt(shape[1])  # 1/sqrt(fan_in)
            w = torch.empty(shape, device=device, dtype=torch.float32)
            w.normal_(0.0, std, generator=gen)
            weights[name] = w.to(torch.bfloat16)
            del w
            # production quantiser (per expert, per output channel amax scale)
            module.load_expert_weight_(name, weights[name])
        module.gate.normal_(0.0, 1.0 / math.sqrt(args.d_head), generator=gen)
        if args.route_skew > 0:
            module.router.expert_bias.normal_(0.0, args.route_skew, generator=gen)

        x = torch.empty(
            args.tokens, args.heads, args.d_head, device=device, dtype=torch.float32
        )
        x.normal_(0.0, 1.0, generator=gen)
        x = x.to(torch.bfloat16)
        topk_probs, topk_indices = module._route(x)
        gather_ids, probs, expert_offsets = flash_mh_moe_global_sort(
            topk_probs=topk_probs, topk_indices=topk_indices, num_experts=args.experts
        )
    torch.cuda.empty_cache()
    return BenchInputs(
        module=module,
        weights_bf16=weights,
        x=x,
        gather_ids=gather_ids,
        probs=probs,
        expert_offsets=expert_offsets,
        topk_probs=topk_probs,
        topk_indices=topk_indices,
        num_experts=args.experts,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  Mode registry: name -> callable(BenchInputs) -> (S, H, d_head) output
#  Only what exists today is registered.  A future mode (e.g. a kernel that
#  reads FP8 weights directly) is one more entry here.
# ═══════════════════════════════════════════════════════════════════════════


@dataclasses.dataclass(frozen=True)
class Mode:
    name: str
    fn: Callable[[BenchInputs], torch.Tensor]
    description: str
    reference: bool = False  # slow ground truth, not timed in the tile sweep


MODES: dict[str, Mode] = {}


def register_mode(name: str, description: str, reference: bool = False):
    def deco(fn):
        MODES[name] = Mode(name, fn, description, reference)
        return fn

    return deco


def _triton_fwd(inp: BenchInputs, w: dict[str, torch.Tensor]) -> torch.Tensor:
    from inference.flash_mh_moe import flash_mh_moe_fwd

    return flash_mh_moe_fwd(
        x=inp.x,
        gather_ids=inp.gather_ids,
        probs=inp.probs,
        expert_offsets=inp.expert_offsets,
        W_gate=w["W_gate"],
        W_up=w["W_up"],
        W_down=w["W_down"],
    )


@register_mode("triton_bf16", "Triton kernel on unquantised bf16 weights (kernel alone)")
def mode_triton_bf16(inp: BenchInputs) -> torch.Tensor:
    return _triton_fwd(inp, inp.weights_bf16)


@register_mode(
    "triton_fp8_storage",
    "production today: _expert_weight() x3 (FP8->bf16) then the Triton kernel",
)
def mode_triton_fp8_storage(inp: BenchInputs) -> torch.Tensor:
    return _triton_fwd(inp, inp.dequantised())


def _torch_reference(inp: BenchInputs, w: dict[str, torch.Tensor]) -> torch.Tensor:
    """Same maths in plain fp32 PyTorch, one expert at a time, no bf16 rounding
    of intermediates.  Returns fp32 (S, H, d_head)."""
    S, H, D = inp.x.shape
    y = torch.zeros(S * H, D, device=inp.x.device, dtype=torch.float32)
    offs = inp.expert_offsets.tolist()
    x_flat = inp.x.reshape(S * H, D)
    for e in range(len(offs) - 1):
        lo, hi = offs[e], offs[e + 1]
        if hi == lo:
            continue
        head = e // inp.num_experts
        rows = inp.gather_ids[lo:hi].long() * H + head
        xe = x_flat[rows].float()
        gate = xe @ w["W_gate"][e].float()
        up = xe @ w["W_up"][e].float()
        gate = gate.clamp(max=7.0)
        up = up.clamp(min=-7.0, max=7.0)
        hidden = gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
        out = (hidden @ w["W_down"][e].float()) * inp.probs[lo:hi, None]
        y.index_add_(0, rows, out)
    return y.view(S, H, D)


@register_mode("torch_ref_fp32", "plain PyTorch fp32 maths, bf16 weights", reference=True)
def mode_torch_ref(inp: BenchInputs) -> torch.Tensor:
    return _torch_reference(inp, inp.weights_bf16)


@register_mode(
    "torch_ref_fp32_fp8w",
    "plain PyTorch fp32 maths, FP8-storage (dequantised) weights",
    reference=True,
)
def mode_torch_ref_fp8w(inp: BenchInputs) -> torch.Tensor:
    w = inp.dequantised()
    return _torch_reference(inp, w)


# ═══════════════════════════════════════════════════════════════════════════
#  FP8 -> bf16 conversion benchmark (the model's own _expert_weight)
# ═══════════════════════════════════════════════════════════════════════════


def bench_conversion(inp: BenchInputs, warmup: int, calls: int) -> dict:
    m = inp.module
    out: dict = {"per_tensor": {}}

    for name in EXPERT_NAMES:
        out["per_tensor"][name] = time_calls(lambda n=name: m._expert_weight(n), warmup, calls)

    # all three, held alive together exactly as _flash_forward's call does
    def all_three():
        return [m._expert_weight(n) for n in EXPERT_NAMES]

    out["all_three"] = time_calls(all_three, warmup, calls)

    sync()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ws = all_three()
    sync()
    peak = torch.cuda.max_memory_allocated()
    held = torch.cuda.memory_allocated()
    out["transient_peak_bytes"] = peak - base  # peak extra while converting
    out["transient_held_bytes"] = held - base  # bf16 copies alive during the kernel
    out["fp8_storage_bytes"] = sum(getattr(m, n).numel() for n in EXPERT_NAMES)
    out["scale_bytes"] = sum(getattr(m, f"{n}_scale").numel() * 4 for n in EXPERT_NAMES)
    del ws

    # quantisation error of the weights themselves
    werr = {}
    for name in EXPERT_NAMES:
        werr[name] = rel_err(m._expert_weight(name), inp.weights_bf16[name])["rel_l2"]
    out["weight_rel_l2"] = werr
    torch.cuda.empty_cache()
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  Tile configurations (through MAGI2_MOE_BLOCK_CONFIG, the model's mechanism)
# ═══════════════════════════════════════════════════════════════════════════


def sweep_grid(d_head: int, d_expert: int) -> list[tuple[int, int, int, int, int]]:
    """A grid around the sm_120 default (64, 64, 32, 2, 4)."""
    grid: list[tuple[int, int, int, int, int]] = []

    def add(cfg):
        t, dh, de, _, _ = cfg
        if d_head % dh or d_expert % de:
            return
        if cfg not in grid:
            grid.append(cfg)

    # tile shape, default pipeline settings
    for t in (32, 64, 128):
        for dh in (32, 64, 128):
            for de in (16, 32, 64):
                add((t, dh, de, 2, 4))
    # warps / stages around the most plausible tiles
    for t, dh, de in ((64, 64, 32), (64, 32, 32), (64, 64, 16), (128, 64, 32),
                      (128, 32, 32), (128, 64, 16), (32, 64, 32), (64, 64, 64),
                      (64, 128, 32)):
        for stages, warps in ((2, 8), (1, 4), (3, 4), (1, 8), (3, 8), (4, 4)):
            add((t, dh, de, stages, warps))
    add((64, 256, 32, 2, 4))
    add((64, 256, 32, 1, 4))
    add((128, 64, 32, 2, 8))  # the Hopper / datacenter Blackwell default
    add((256, 32, 16, 1, 8))
    return grid


def set_block_config(cfg: tuple[int, ...] | None) -> None:
    if cfg is None:
        os.environ.pop(BLOCK_ENV, None)
    else:
        os.environ[BLOCK_ENV] = ",".join(str(v) for v in cfg)


def moe_flops(inp: BenchInputs, d_head: int, d_expert: int) -> float:
    # gate + up + down GEMMs, 2 * m * n * k each, over real (token, expert) pairs
    return 3.0 * 2.0 * d_head * d_expert * inp.pairs


def bench_tile(
    inp: BenchInputs,
    cfg: tuple[int, ...] | None,
    args: argparse.Namespace,
    refs: dict[str, torch.Tensor],
    with_fp8_path: bool,
) -> dict:
    from inference.flash_mh_moe.triton.mh_moe_fwd import _select_block_config

    set_block_config(cfg)
    res: dict = {"requested": list(cfg) if cfg else None, "source": "env" if cfg else "model default"}
    try:
        resolved = tuple(_select_block_config())
        res["block_config"] = list(resolved)
        bf16 = MODES["triton_bf16"]
        sync()
        t0 = time.perf_counter()
        y = bf16.fn(inp)  # compiles
        sync()
        res["first_call_s"] = time.perf_counter() - t0
        res["status"] = "ok"
        timing = time_calls(lambda: bf16.fn(inp), args.warmup, args.calls)
        res["kernel"] = timing
        flops = moe_flops(inp, args.d_head, args.d_expert)
        res["tflops"] = flops / (timing["median_ms"] * 1e-3) / 1e12
        res["est_ms_per_step"] = timing["median_ms"] * args.layers_per_step
        if "torch_ref_fp32" in refs:
            res["err_kernel_vs_torch_ref"] = rel_err(y, refs["torch_ref_fp32"])
        y2 = bf16.fn(inp)
        res["err_run_to_run"] = rel_err(y2, y)  # atomic_add ordering noise floor
        del y2
        if with_fp8_path:
            fp8 = MODES["triton_fp8_storage"]
            y8 = fp8.fn(inp)
            sync()
            res["fp8_storage"] = time_calls(lambda: fp8.fn(inp), args.warmup, args.calls)
            res["fp8_storage"]["est_ms_per_step"] = (
                res["fp8_storage"]["median_ms"] * args.layers_per_step
            )
            res["err_fp8_vs_bf16_triton"] = rel_err(y8, y)
            if "torch_ref_fp32" in refs:
                res["err_fp8_triton_vs_torch_ref_bf16w"] = rel_err(y8, refs["torch_ref_fp32"])
            if "torch_ref_fp32_fp8w" in refs:
                res["err_fp8_triton_vs_torch_ref_fp8w"] = rel_err(
                    y8, refs["torch_ref_fp32_fp8w"]
                )
            del y8
        del y
    except Exception as exc:  # noqa: BLE001 - report, do not crash the sweep
        oor = type(exc).__name__ == "OutOfResources"
        res["status"] = "OutOfResources" if oor else "error"
        res["error"] = first_line(exc, 500)
        if not oor and args.verbose:
            traceback.print_exc()
        try:
            sync()
        except Exception as sync_exc:  # noqa: BLE001
            res["error"] += f" | cuda sync after failure: {first_line(sync_exc)}"
    finally:
        set_block_config(None)
        torch.cuda.empty_cache()
    return res


# ═══════════════════════════════════════════════════════════════════════════
#  Feasibility probe: tl.dot with FP8 (e4m3) operands.  PROBE ONLY: a plain
#  tiled GEMM, not a MoE kernel, and not used by the model.
# ═══════════════════════════════════════════════════════════════════════════


@triton.jit
def _probe_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WIDEN_A: tl.constexpr,
    WIDEN_B: tl.constexpr,
):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k in tl.range(0, K, BLOCK_K):
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + (k + offs_k)[None, :] * stride_ak)
        b = tl.load(b_ptr + (k + offs_k)[:, None] * stride_bk + offs_n[None, :] * stride_bn)
        if WIDEN_A:
            a = a.to(tl.bfloat16)
        if WIDEN_B:
            b = b.to(tl.bfloat16)
        acc += tl.dot(a, b)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc)


_MMA_RE = re.compile(r"\b((?:wg)?mma\.[\w.]+|tcgen05\.[\w.]+)")
_CVT_RE = re.compile(r"\b(cvt\.[\w.]+\s+%\w+)")


def _analyse_asm(compiled) -> dict:
    info: dict = {}
    asm = getattr(compiled, "asm", None)
    if not asm:
        return {"note": "no .asm on compiled kernel object"}
    info["asm_keys"] = sorted(asm.keys())
    ptx = asm.get("ptx")
    if isinstance(ptx, bytes):
        ptx = ptx.decode("utf-8", "replace")
    if ptx:
        info["ptx_target"] = next(
            (ln.strip() for ln in ptx.splitlines() if ln.strip().startswith(".target")), None
        )
        info["ptx_tensor_core_instructions"] = dict(Counter(_MMA_RE.findall(ptx)))
        cvt = Counter(re.sub(r"\s+%\w+$", "", m) for m in _CVT_RE.findall(ptx))
        info["ptx_cvt_instructions"] = dict(cvt.most_common(12))
        info["ptx_mentions_e4m3"] = "e4m3" in ptx
        info["ptx_lines"] = ptx.count("\n")
    for key in ("ttgir", "ttir"):
        ir = asm.get(key)
        if isinstance(ir, bytes):
            ir = ir.decode("utf-8", "replace")
        if ir:
            info[f"{key}_dot_lines"] = [
                ln.strip()[:400] for ln in ir.splitlines() if "tt.dot" in ln
            ][:4]
            info[f"{key}_fp_casts"] = dict(
                Counter(re.findall(r"(tt\.fp_to_fp|arith\.extf|arith\.truncf)", ir))
            )
    return info


def probe_fp8_dot(args: argparse.Namespace, device: torch.device) -> dict:
    fp8 = torch.float8_e4m3fn
    n = args.probe_size
    bm, bn, bk = args.probe_blocks
    gen = torch.Generator(device=device).manual_seed(args.seed + 1)
    a32 = torch.randn(n, n, device=device, generator=gen)
    b32 = torch.randn(n, n, device=device, generator=gen) / math.sqrt(n)
    cap = torch.cuda.get_device_capability()
    out: dict = {
        "triton_version": triton.__version__,
        "device_capability": list(cap),
        "size": n,
        "blocks": [bm, bn, bk],
        "variants": {},
    }
    variants = [
        # name, a dtype, b dtype, widen_a, widen_b, what it stands for
        ("bf16_x_bf16", torch.bfloat16, torch.bfloat16, False, False, "control (today)"),
        ("fp8_x_fp8", fp8, fp8, False, False, "w8a8: tl.dot on e4m3 operands"),
        ("bf16_x_fp8", torch.bfloat16, fp8, False, False, "mixed operands, no cast"),
        ("bf16_x_fp8_widened", torch.bfloat16, fp8, False, True,
         "w8a16: load e4m3, cast to bf16 in-kernel, bf16 dot"),
        ("fp8_x_fp8_widened", fp8, fp8, True, True, "both loaded as e4m3, cast to bf16"),
    ]
    flops = 2.0 * n * n * n
    for name, da, db, wa, wb, desc in variants:
        v: dict = {"description": desc}
        out["variants"][name] = v
        try:
            a = a32.to(da)
            b = b32.to(db)
            c = torch.empty(n, n, device=device, dtype=torch.float32)

            def run():
                return _probe_gemm_kernel[(n // bm, n // bn)](
                    a, b, c, n,
                    a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                    c.stride(0), c.stride(1),
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, WIDEN_A=wa, WIDEN_B=wb,
                    num_stages=2, num_warps=4,
                )

            compiled = run()
            sync()
            v["compiled"] = True
            v["ran"] = True
            ref = a.float() @ b.float()  # exact product of the stored values
            v["err_vs_fp32_matmul_of_same_operands"] = rel_err(c, ref)
            v["err_vs_unquantised_fp32"] = rel_err(c, a32 @ b32)
            timing = time_calls(run, 3, max(10, args.calls))
            v["timing"] = timing
            v["tflops"] = flops / (timing["median_ms"] * 1e-3) / 1e12
            v["asm"] = _analyse_asm(compiled)
        except Exception as exc:  # noqa: BLE001
            v.setdefault("compiled", False)
            v["ran"] = False
            v["error_type"] = type(exc).__name__
            v["error"] = str(exc)[-3000:]  # verbatim (tail if very long)
            v["traceback_tail"] = traceback.format_exc()[-1500:]
            try:
                sync()
            except Exception as sync_exc:  # noqa: BLE001
                v["cuda_sync_after_failure"] = first_line(sync_exc)
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  Reporting
# ═══════════════════════════════════════════════════════════════════════════


def _fmt(v, spec=".2f", dash="-"):
    return dash if v is None else format(v, spec)


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))


def print_report(report: dict) -> None:
    env, shp = report["env"], report.get("shapes")
    print("\n=== environment ===")
    for k in ("gpu", "capability", "torch", "triton", "cuda", "deterministic"):
        print(f"{k:>14}: {env.get(k)}")
    if shp:
        print("\n=== shapes (one MoE layer, one GPU) ===")
        for k, v in shp.items():
            print(f"{k:>26}: {v}")
    conv = report.get("conversion")
    if conv:
        print("\n=== FP8 -> bf16 conversion (CoreMultiHeadMoE._expert_weight) ===")
        rows = [
            [n, _fmt(t["median_ms"]), _fmt(t["min_ms"]), _fmt(t["p90_ms"]),
             format(conv["weight_rel_l2"][n], ".3e")]
            for n, t in conv["per_tensor"].items()
        ]
        a = conv["all_three"]
        rows.append(["all three", _fmt(a["median_ms"]), _fmt(a["min_ms"]), _fmt(a["p90_ms"]), ""])
        print_table(["tensor", "median ms", "min ms", "p90 ms", "weight rel err"], rows)
        gib = 1 << 30
        print(f"transient peak while converting : {conv['transient_peak_bytes'] / gib:.2f} GiB")
        print(f"bf16 copies held for the kernel : {conv['transient_held_bytes'] / gib:.2f} GiB")
        print(f"FP8 storage (3 tensors)         : {conv['fp8_storage_bytes'] / gib:.2f} GiB")
        print(f"est. per denoising step ({report['args']['layers_per_step']} layers): "
              f"{a['median_ms'] * report['args']['layers_per_step']:.0f} ms")
    tiles = report.get("tiles")
    if tiles:
        print("\n=== MoE Triton kernel (bf16 weights), per tile configuration ===")
        rows = []
        for t in tiles:
            cfgs = ",".join(map(str, t.get("block_config") or t["requested"] or []))
            if t["status"] != "ok":
                rows.append([cfgs, t["source"], t["status"], "", "", "", "", "", t.get("error", "")[:90]])
                continue
            e = t.get("err_kernel_vs_torch_ref", {}).get("rel_l2")
            rows.append([
                cfgs, t["source"], "ok", _fmt(t["kernel"]["median_ms"]),
                _fmt(t["kernel"]["min_ms"]), _fmt(t["tflops"], ".1f"),
                _fmt(t["est_ms_per_step"], ".0f"), _fmt(e, ".3e"),
                f"first call {t['first_call_s']:.1f}s",
            ])
        print_table(["T,DH,DE,ST,W", "source", "status", "median ms", "min ms", "TFLOP/s",
                     "ms/step", "err vs torch", "note"], rows)
        for t in tiles:
            if "fp8_storage" not in t:
                continue
            f = t["fp8_storage"]
            cfgs = ",".join(map(str, t["block_config"]))
            print(f"\n--- production path (FP8 storage -> bf16 -> kernel), tile {cfgs} ---")
            print(f"conversion + kernel      : {f['median_ms']:.2f} ms median "
                  f"({f['est_ms_per_step']:.0f} ms per step)")
            for key, label in (
                ("err_fp8_vs_bf16_triton", "FP8 storage vs bf16 (both Triton)"),
                ("err_fp8_triton_vs_torch_ref_bf16w", "FP8 Triton vs fp32 torch ref (bf16 w)"),
                ("err_fp8_triton_vs_torch_ref_fp8w", "FP8 Triton vs fp32 torch ref (FP8 w)"),
                ("err_kernel_vs_torch_ref", "bf16 Triton vs fp32 torch ref"),
                ("err_run_to_run", "bf16 Triton run-to-run"),
            ):
                if key in t:
                    print(f"{label:<40}: rel {t[key]['rel_l2']:.3e}  max abs {t[key]['max_abs']:.3e}")
    refs = report.get("reference_errors")
    if refs:
        print("\n=== reference (plain PyTorch fp32) ===")
        for k, v in refs.items():
            print(f"{k:<44}: {v}")
    probe = report.get("fp8_dot_probe")
    if probe:
        print(f"\n=== FP8 tl.dot probe (Triton {probe['triton_version']}, "
              f"sm_{probe['device_capability'][0]}{probe['device_capability'][1]}, "
              f"{probe['size']}^3 GEMM, blocks {probe['blocks']}) ===")
        rows = []
        for name, v in probe["variants"].items():
            if v.get("ran"):
                mma = v.get("asm", {}).get("ptx_tensor_core_instructions", {})
                rows.append([
                    name, "ok", _fmt(v["timing"]["median_ms"]), _fmt(v["tflops"], ".1f"),
                    format(v["err_vs_fp32_matmul_of_same_operands"]["rel_l2"], ".2e"),
                    "; ".join(f"{k} x{n}" for k, n in mma.items()) or "(no mma found)",
                ])
            else:
                rows.append([name, "FAILED", "", "", "", f"{v['error_type']}: "
                             + v["error"].strip().splitlines()[-1][:110]])
        print_table(["variant", "status", "median ms", "TFLOP/s", "rel err", "tensor-core PTX / error"], rows)


# ═══════════════════════════════════════════════════════════════════════════
#  main
# ═══════════════════════════════════════════════════════════════════════════


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("shapes (defaults: one preview MoE layer on one of 2 GPUs, 540p/10s, batch 2)")
    g.add_argument("--tokens", type=int, default=DEFAULT_TOKENS,
                   help="rows S of x after ep_dispatch (all tokens of the cond+uncond batch)")
    g.add_argument("--heads", type=int, default=6, help="local MoE heads (12 / ep_size 2)")
    g.add_argument("--experts", type=int, default=256, help="experts per head")
    g.add_argument("--d-head", type=int, default=256)
    g.add_argument("--d-expert", type=int, default=1280)
    g.add_argument("--top-k", type=int, default=6)
    g.add_argument("--route-scale", type=float, default=4.9)
    g.add_argument("--route-skew", type=float, default=0.0,
                   help="std of a random per-expert routing bias (0 = near-uniform load)")
    g.add_argument("--weight-std-scale", type=float, default=1.0,
                   help="weights ~ N(0, (scale/sqrt(fan_in))^2)")
    g.add_argument("--layers-per-step", type=int, default=36,
                   help="MoE kernel calls per denoising step per GPU (36 MoE layers x 1 forward)")
    t = p.add_argument_group("timing")
    t.add_argument("--warmup", type=int, default=5)
    t.add_argument("--calls", type=int, default=25, help="timed calls (median reported)")
    t.add_argument("--seed", type=int, default=0)
    s = p.add_argument_group("tile configurations")
    s.add_argument("--block-config", type=parse_block_config, action="append", default=[],
                   metavar="T,DH,DE,STAGES,WARPS", help="extra tile config (repeatable)")
    s.add_argument("--sweep", action="store_true", help="sweep a grid around the sm_120 default")
    s.add_argument("--sweep-shard", default="0/1", metavar="I/N",
                   help="run only shard I of N of the sweep grid (to keep runs short)")
    s.add_argument("--list-sweep", action="store_true", help="print the sweep grid and exit")
    s.add_argument("--no-default-config", action="store_true",
                   help="skip the model-default tile (useful for later sweep shards)")
    o = p.add_argument_group("what to run / output")
    o.add_argument("--probe-fp8-dot", action="store_true", help="run the FP8 tl.dot feasibility probe")
    o.add_argument("--probe-only", action="store_true", help="only the probe, no MoE bench")
    o.add_argument("--probe-size", type=int, default=4096, help="probe GEMM is size^3")
    o.add_argument("--probe-blocks", type=lambda v: tuple(int(i) for i in v.split(",")),
                   default=(64, 64, 64), metavar="BM,BN,BK")
    o.add_argument("--skip-reference", action="store_true", help="skip the PyTorch fp32 reference")
    o.add_argument("--skip-conversion", action="store_true", help="skip the FP8->bf16 conversion bench")
    o.add_argument("--json", type=Path, default=None, metavar="FILE")
    o.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    grid = sweep_grid(args.d_head, args.d_expert) if args.sweep or args.list_sweep else []
    shard_i, shard_n = (int(v) for v in args.sweep_shard.split("/"))
    grid = [c for i, c in enumerate(grid) if i % shard_n == shard_i]
    if args.list_sweep:
        for c in grid:
            print(",".join(map(str, c)))
        return 0
    if not torch.cuda.is_available():
        print("CUDA is not available; this bench needs one GPU.", file=sys.stderr)
        return 2

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False  # exact fp32 reference
    report: dict = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "env": {
            "gpu": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "cuda": torch.version.cuda,
            "deterministic": os.environ.get("MAGI2_DETERMINISTIC", "0"),
            "env_block_config_at_start": os.environ.get(BLOCK_ENV),
            "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        },
        "modes": {n: m.description for n, m in MODES.items()},
    }
    if report["env"]["env_block_config_at_start"]:
        print(f"note: ignoring {BLOCK_ENV} from the environment; use --block-config", file=sys.stderr)

    if not args.probe_only:
        t0 = time.perf_counter()
        inp = build_inputs(args, device)
        counts = inp.expert_offsets.diff()
        report["shapes"] = {
            "x (S, H, d_head)": list(inp.x.shape),
            "local experts (H * E)": args.heads * args.experts,
            "W_gate / W_up": list(inp.weights_bf16["W_gate"].shape),
            "W_down": list(inp.weights_bf16["W_down"].shape),
            "top_k": args.top_k,
            "(token, expert) pairs T": inp.pairs,
            "pairs per expert min/mean/max": [int(counts.min()), float(counts.float().mean()), int(counts.max())],
            "GFLOP per call": moe_flops(inp, args.d_head, args.d_expert) / 1e9,
            "setup_s": round(time.perf_counter() - t0, 1),
        }
        print(f"[bench] inputs built in {time.perf_counter() - t0:.1f}s, T={inp.pairs}", file=sys.stderr)

        refs: dict[str, torch.Tensor] = {}
        if not args.skip_reference:
            report["reference_errors"] = {}
            for name in ("torch_ref_fp32", "torch_ref_fp32_fp8w"):
                sync()
                t0 = time.perf_counter()
                refs[name] = MODES[name].fn(inp)
                sync()
                report["reference_errors"][f"{name} seconds"] = round(time.perf_counter() - t0, 2)
            e = rel_err(refs["torch_ref_fp32_fp8w"], refs["torch_ref_fp32"])
            report["reference_errors"]["FP8-storage vs bf16 weights (both fp32 torch) rel_l2"] = e["rel_l2"]
            report["reference_errors"]["... max_abs / ref_rms"] = [e["max_abs"], e["ref_rms"]]
            report["err_fp8w_vs_bf16w_torch_ref"] = e

        if not args.skip_conversion:
            report["conversion"] = bench_conversion(inp, args.warmup, args.calls)

        configs: list[tuple[int, ...] | None] = [] if args.no_default_config else [None]
        configs += [c for c in args.block_config]
        configs += [c for c in grid if c not in configs]
        report["tiles"] = []
        for i, cfg in enumerate(configs):
            res = bench_tile(inp, cfg, args, refs, with_fp8_path=(i == 0 and not args.skip_conversion))
            report["tiles"].append(res)
            ms = res.get("kernel", {}).get("median_ms")
            print(f"[bench] tile {res.get('block_config') or cfg}: {res['status']}"
                  + (f" {ms:.2f} ms" if ms else f" {res.get('error', '')[:120]}"), file=sys.stderr)
            if args.json:  # keep partial results if a later config kills the run
                _write_json(args.json, report)
        del inp, refs
        torch.cuda.empty_cache()

    if args.probe_fp8_dot or args.probe_only:
        report["fp8_dot_probe"] = probe_fp8_dot(args, device)

    print_report(report)
    if args.json:
        _write_json(args.json, report)
        print(f"\njson -> {args.json}")
    return 0


def _write_json(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, default=str))
    tmp.replace(path)


if __name__ == "__main__":
    sys.exit(main())
