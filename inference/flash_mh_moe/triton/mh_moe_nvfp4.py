# Copyright (c) 2026 SandAI. All Rights Reserved.
# Apache-2.0.

from __future__ import annotations

import torch
import triton
import triton.language as tl

from inference.flash_mh_moe.nvfp4 import _e2m1_decode
from inference.flash_mh_moe.triton.mh_moe_fwd import (
    _binary_search_expert_id,
    _scatter_back,
    _select_block_config,
    _swiglu7_fwd,
)


@triton.jit
def _nvfp4_block(q_ptr, bs_ptr, s_ptr, expert_id, rows, cols, ROWS: tl.constexpr, COLS: tl.constexpr):
    half_cols: tl.constexpr = COLS // 2
    byte = tl.load(
        q_ptr
        + expert_id * ROWS * half_cols
        + rows[:, None] * half_cols
        + cols[None, :] // 2
    ).to(tl.int32)
    code = tl.where((cols[None, :] % 2) == 0, byte >> 4, byte & 15)
    block_scale = tl.load(
        bs_ptr
        + expert_id * (ROWS // 16) * COLS
        + (rows[:, None] // 16) * COLS
        + cols[None, :]
    ).to(tl.float32)
    scale = tl.load(s_ptr + expert_id)
    return (_e2m1_decode(code) * (block_scale * scale)).to(tl.bfloat16)


@triton.jit
def _mh_moe_nvfp4_kernel(
    x_ptr,
    wg_ptr,
    wg_bs_ptr,
    wg_s_ptr,
    wu_ptr,
    wu_bs_ptr,
    wu_s_ptr,
    wd_ptr,
    wd_bs_ptr,
    wd_s_ptr,
    y_ptr,
    gather_ids_ptr,
    probs_ptr,
    expert_offsets_ptr,
    cu_expert_tile_counts_ptr,
    stride_x_s,
    stride_x_h,
    stride_x_dh,
    stride_y_s,
    stride_y_h,
    stride_y_dh,
    D_HEAD: tl.constexpr,
    D_EXPERT: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    LOG2_NUM_EXPERTS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DH: tl.constexpr,
    BLOCK_DE: tl.constexpr,
    ACC_DTYPE: tl.constexpr = tl.float32,
    DETERMINISTIC: tl.constexpr = False,
):
    tile_id = tl.program_id(0)
    total_tiles = tl.load(cu_expert_tile_counts_ptr + NUM_EXPERTS)
    if tile_id >= total_tiles:
        return

    expert_id = _binary_search_expert_id(
        cu_expert_tile_counts_ptr, tile_id, NUM_EXPERTS, LOG2_NUM_EXPERTS
    )
    expert_id_i64 = expert_id.to(tl.int64)
    head_id = expert_id // (NUM_EXPERTS // NUM_HEADS)
    tile_in_expert = tile_id - tl.load(cu_expert_tile_counts_ptr + expert_id)
    token_start = tl.load(expert_offsets_ptr + expert_id) + tile_in_expert * BLOCK_T
    expert_end = tl.load(expert_offsets_ptr + expert_id + 1)
    n = tl.minimum(token_start + BLOCK_T, expert_end) - token_start

    block_dh_offs = tl.arange(0, BLOCK_DH)
    block_de_offs = tl.arange(0, BLOCK_DE)
    block_t_offs = tl.arange(0, BLOCK_T)
    dh_offs = tl.arange(0, D_HEAD)
    block_token_offs = token_start + block_t_offs
    block_token_mask = block_t_offs < n

    gather_ids = tl.load(gather_ids_ptr + block_token_offs, mask=block_token_mask, other=0)
    probs = tl.load(probs_ptr + block_token_offs, mask=block_token_mask, other=0.0)
    x_offs = gather_ids * stride_x_s + head_id * stride_x_h

    y_acc = tl.zeros([BLOCK_T, D_HEAD], dtype=ACC_DTYPE)
    for dexpert_start in tl.range(0, D_EXPERT, BLOCK_DE):
        dexpert_block_offs = dexpert_start + block_de_offs
        gate_acc = tl.zeros([BLOCK_T, BLOCK_DE], dtype=ACC_DTYPE)
        up_acc = tl.zeros([BLOCK_T, BLOCK_DE], dtype=ACC_DTYPE)
        for dhead_start in tl.static_range(0, D_HEAD, BLOCK_DH):
            dhead_block_offs = dhead_start + block_dh_offs
            x_block = tl.load(
                x_ptr + x_offs[:, None] + dhead_block_offs[None, :] * stride_x_dh,
                mask=block_token_mask[:, None],
                other=0.0,
            )
            w_gate = _nvfp4_block(
                wg_ptr, wg_bs_ptr, wg_s_ptr, expert_id_i64,
                dhead_block_offs, dexpert_block_offs, D_HEAD, D_EXPERT,
            )
            w_up = _nvfp4_block(
                wu_ptr, wu_bs_ptr, wu_s_ptr, expert_id_i64,
                dhead_block_offs, dexpert_block_offs, D_HEAD, D_EXPERT,
            )
            gate_acc += tl.dot(x_block, w_gate)
            up_acc += tl.dot(x_block, w_up)

        hidden = _swiglu7_fwd(gate_acc, up_acc, x_ptr.dtype.element_ty)
        w_down = _nvfp4_block(
            wd_ptr, wd_bs_ptr, wd_s_ptr, expert_id_i64,
            dexpert_block_offs, dh_offs, D_EXPERT, D_HEAD,
        )
        y_acc += tl.dot(hidden, w_down)

    y_acc = y_acc * probs[:, None]
    if DETERMINISTIC:
        y_ptrs = y_ptr + block_token_offs[:, None] * stride_y_s + dh_offs[None, :] * stride_y_dh
        tl.store(y_ptrs, y_acc.to(y_ptr.dtype.element_ty), mask=block_token_mask[:, None])
    else:
        y_offs = gather_ids * stride_y_s + head_id * stride_y_h
        y_ptrs = y_ptr + y_offs[:, None] + dh_offs[None, :] * stride_y_dh
        tl.atomic_add(y_ptrs, y_acc.to(y_ptr.dtype.element_ty), mask=block_token_mask[:, None])


def mh_moe_fwd_nvfp4_func(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    W_gate: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    W_up: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    W_down: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    deterministic: bool = False,
) -> torch.Tensor:
    T = gather_ids.size(0)
    if T == 0:
        return torch.zeros_like(x)
    for parts in (W_gate, W_up, W_down):
        if not all(tensor.is_contiguous() for tensor in parts):
            raise ValueError("Fused NVFP4 MoE requires contiguous codes and scales")

    num_heads = x.size(1)
    d_head, d_expert = x.size(2), W_down[0].size(1)
    BLOCK_T, BLOCK_DH, BLOCK_DE, NUM_STAGES, NUM_WARPS = _select_block_config()
    if d_head % BLOCK_DH or d_expert % BLOCK_DE:
        raise ValueError(f"Unsupported MoE tile geometry: d_head={d_head}, d_expert={d_expert}")

    y = torch.empty(T, 1, d_head, device=x.device, dtype=x.dtype) if deterministic else torch.zeros_like(x)
    num_flatten_experts = expert_offsets.size(0) - 1
    num_flatten_experts_log2 = max(1, (num_flatten_experts).bit_length())
    expert_token_counts = expert_offsets.diff()
    expert_tile_counts = (expert_token_counts + BLOCK_T - 1) // BLOCK_T
    cu_expert_tile_counts = torch.cat([
        torch.zeros(1, dtype=torch.int32, device=expert_offsets.device),
        torch.cumsum(expert_tile_counts, dim=0, dtype=torch.int32),
    ])
    grid_size = (T + BLOCK_T - 1) // BLOCK_T + num_flatten_experts

    _mh_moe_nvfp4_kernel[(grid_size,)](
        x_ptr=x,
        wg_ptr=W_gate[0],
        wg_bs_ptr=W_gate[1].view(torch.float8_e4m3fn),
        wg_s_ptr=W_gate[2],
        wu_ptr=W_up[0],
        wu_bs_ptr=W_up[1].view(torch.float8_e4m3fn),
        wu_s_ptr=W_up[2],
        wd_ptr=W_down[0],
        wd_bs_ptr=W_down[1].view(torch.float8_e4m3fn),
        wd_s_ptr=W_down[2],
        y_ptr=y,
        gather_ids_ptr=gather_ids,
        probs_ptr=probs,
        expert_offsets_ptr=expert_offsets,
        cu_expert_tile_counts_ptr=cu_expert_tile_counts,
        stride_x_s=x.stride(0),
        stride_x_h=x.stride(1),
        stride_x_dh=x.stride(2),
        stride_y_s=y.stride(0),
        stride_y_h=y.stride(1),
        stride_y_dh=y.stride(2),
        D_HEAD=d_head,
        D_EXPERT=d_expert,
        NUM_HEADS=num_heads,
        NUM_EXPERTS=num_flatten_experts,
        LOG2_NUM_EXPERTS=num_flatten_experts_log2,
        BLOCK_T=BLOCK_T,
        BLOCK_DH=BLOCK_DH,
        BLOCK_DE=BLOCK_DE,
        ACC_DTYPE=tl.float32,
        DETERMINISTIC=deterministic,
        num_stages=NUM_STAGES,
        num_warps=NUM_WARPS,
    )
    if deterministic:
        y = _scatter_back(
            y_sorted=y.view(T, d_head),
            ref_y=x,
            gather_ids=gather_ids,
            expert_offsets=expert_offsets,
            num_flatten_experts=num_flatten_experts,
            num_heads=num_heads,
        )
    return y
