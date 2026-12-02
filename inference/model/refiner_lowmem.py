# Copyright (c) 2026 SandAI. All Rights Reserved.
# Apache-2.0.
"""Memory-bounded refiner forward (``MAGI2_REFINER_LOWMEM=1``).

The stock forward treats the whole clip as one sequence and materialises every
intermediate at full length: at 1080p (514,080 video tokens, hidden 4096) that
is 7.85 GiB per fp32 activation, 11.8 GiB for the fp32 qkv projection and
41.8 GiB for the fp32 MLP up-projection, which does not fit one 96 GB card.

Nothing here changes the maths. The same modules and the same attention op are
called; only the *extent* of each call changes:

* Per-token work (adapters, RMS norms, qkv / gate / proj linears, q/k norm,
  RoPE, the MLP, the final norm + projection) runs over slices of the
  modality-sorted sequence and writes into preallocated full-length buffers.
* Attention runs over groups of query heads with their matching KV heads
  (heads are independent; the q:kv group ratio is kept). Each group's output
  overwrites that group's (now dead) queries.
* The residual stream is updated in place, in the dtype the stock code holds
  (bf16 until the first MLP add promotes it to fp32, then fp32).

Full-length tensors alive at the peak (1080p): residual fp32 7.85 GiB, q/out
bf16 3.93 GiB, k and v bf16 0.98 GiB each, gate fp32 0.06 GiB, RoPE table.

Tunables:
  MAGI2_REFINER_32GB           1 = direct source inputs, early fp32 promotion,
                               outer-scope memory logging, 4096-token default
  MAGI2_REFINER_CPU_ACTIVATIONS  1 = hold Q/K/V and the residual in host RAM
                               between operations (requires 32 GiB mode)
  MAGI2_REFINER_LOWMEM_TOKENS  tokens per slice for per-token work (default 16384)
  MAGI2_REFINER_LOWMEM_HEADS   query heads per attention call (default 8; 0 = all)
  MAGI2_REFINER_LOWMEM_LOG     1 = print peak memory and time per forward
"""

from __future__ import annotations

import os
import time
from typing import Iterator, List, Tuple

import torch


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


class _ChunkDispatcher:
    """Stands in for ModalityDispatcher on a slice that holds a single modality.

    ``dispatch`` hands the slice to its own expert and empty tensors to the
    others, so the unmodified MoE modules (norms, linears, LoRA) do exactly
    their per-expert computation on it.
    """

    def __init__(self, expert: int, num_modalities: int):
        self.expert = expert
        self.num_modalities = num_modalities

    def dispatch(self, x: torch.Tensor) -> List[torch.Tensor]:
        groups = [x[:0]] * self.num_modalities
        groups[self.expert] = x
        return groups

    def undispatch(self, *groups: torch.Tensor) -> torch.Tensor:
        return groups[self.expert]


def _slices(group_sizes: List[int], tokens: int) -> Iterator[Tuple[int, int, int]]:
    """(modality, start, end) over the modality-sorted sequence."""
    offset = 0
    for modality, size in enumerate(group_sizes):
        for a in range(offset, offset + size, tokens):
            yield modality, a, min(a + tokens, offset + size)
        offset += size


def _log_memory(label: str) -> None:
    print(
        f"[magi2 refiner 32gb] {label} "
        f"alloc={torch.cuda.memory_allocated() / 2**30:.2f}GiB "
        f"reserved={torch.cuda.memory_reserved() / 2**30:.2f}GiB "
        f"peak_alloc={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB "
        f"peak_reserved={torch.cuda.max_memory_reserved() / 2**30:.2f}GiB",
        flush=True,
    )


def _park_refiner_layer_cpu(layer: torch.nn.Module, backup, prefix: str) -> None:
    params, buffers, _ = backup
    for name, tensor in layer.named_parameters():
        tensor.data = params[f"{prefix}.{name}"]
    for name, tensor in layer.named_buffers():
        tensor.data = buffers[f"{prefix}.{name}"]


def _residual_add(hidden, promoted, a: int, b: int, update):
    """hidden[a:b] + update with the stock dtype promotion.

    Same dtype: in place. Otherwise (bf16 stream + fp32 update, once, at the
    first MLP) the sum goes into a new stream of the promoted dtype.
    """
    out_dtype = torch.promote_types(hidden.dtype, update.dtype)
    if out_dtype == hidden.dtype:
        hidden[a:b].add_(update)
        return promoted
    if promoted is None:
        promoted = torch.empty(hidden.shape, dtype=out_dtype, device=hidden.device)
    torch.add(hidden[a:b], update, out=promoted[a:b])
    return promoted


def _layer_forward(layer, hidden, cos_emb, sin_emb, perm, group_sizes, local_attn_handler,
                   cp_split_sizes, tokens: int, heads: int, promote_before_mlp: bool = False,
                   layer_idx: int = -1, log: bool = False):
    from inference.model import magi2_refiner as R

    attn = layer.attention
    cfg = attn.config
    n_tok = hidden.shape[0]
    hq, hkv, hd = cfg.num_heads_q, cfg.num_heads_kv, cfg.head_dim
    cpu_activations = promote_before_mlp and os.environ.get("MAGI2_REFINER_CPU_ACTIVATIONS") == "1"
    dev = torch.device("cuda", torch.cuda.current_device()) if cpu_activations else hidden.device
    if cpu_activations:
        hidden = hidden.cpu()
    bf16 = torch.bfloat16

    # Head-major so that a head group is one contiguous block for the kernel.
    qkv_device = "cpu" if cpu_activations else dev
    q_all = torch.empty(hq, n_tok, hd, dtype=bf16, device=qkv_device)
    k_all = torch.empty(hkv, n_tok, hd, dtype=bf16, device=qkv_device)
    v_all = torch.empty(hkv, n_tok, hd, dtype=bf16, device=qkv_device)
    g_all = (
        torch.empty(n_tok, hq, dtype=torch.float32, device=dev)
        if cfg.enable_attn_gating else None
    )

    # 1) pre-norm, qkv (+gate) projection, q/k norm, RoPE: per token.
    for modality, a, b in _slices(group_sizes, tokens):
        d = _ChunkDispatcher(modality, len(group_sizes))
        idx = perm[a:b]
        hn = attn.pre_norm(hidden[a:b].to(dev), modality_dispatcher=d).to(bf16)
        qkv = attn.linear_qkv(hn, modality_dispatcher=d).to(torch.float32)
        q, k, v = torch.split(qkv, [attn.q_size, attn.kv_size, attn.kv_size], dim=1)
        q = q.view(-1, hq, hd)
        k = k.view(-1, hkv, hd)
        v = v.view(-1, hkv, hd)
        if g_all is not None:
            g_all[a:b] = attn.linear_g(hn, modality_dispatcher=d).to(torch.float32)
        del hn
        q = attn.q_norm(q, modality_dispatcher=d)
        k = attn.k_norm(k, modality_dispatcher=d)
        cos, sin = cos_emb[idx], sin_emb[idx]
        q = R.apply_rotary_emb(q.unsqueeze(0), cos, sin).squeeze(0)
        k = R.apply_rotary_emb(k.unsqueeze(0), cos, sin).squeeze(0)
        # The stock path un-permutes, then casts q/k/v to bf16 for the kernel.
        qkv_idx = idx.cpu() if cpu_activations else idx
        q_all[:, qkv_idx] = q.transpose(0, 1).to(bf16).to(qkv_device)
        k_all[:, qkv_idx] = k.transpose(0, 1).to(bf16).to(qkv_device)
        v_all[:, qkv_idx] = v.transpose(0, 1).to(bf16).to(qkv_device)
        del qkv, q, k, v, cos, sin

    # 2) attention, one group of query heads (and its KV heads) at a time.
    ratio = hq // hkv
    step = hq if heads <= 0 else max(ratio, (min(heads, hq) // ratio) * ratio)
    for h0 in range(0, hq, step):
        h1 = min(h0 + step, hq)
        qg = q_all[h0:h1].transpose(0, 1).to(dev)
        kg = k_all[h0 // ratio:h1 // ratio].transpose(0, 1).to(dev)
        vg = v_all[h0 // ratio:h1 // ratio].transpose(0, 1).to(dev)
        if cfg.use_local_attn:
            out, _ = R._magi2_op("flex_flash_attn_func")(
                qg, kg, vg,
                local_attn_handler.q_ranges,
                local_attn_handler.k_ranges,
                local_attn_handler.attn_type_map,
                local_attn_handler.max_seqlen_q,
                bool(getattr(local_attn_handler, "auto_range_merge", False)),
            )
        else:
            out = R._magi2_op("flash_attn_func")(
                qg.unsqueeze(0), kg.unsqueeze(0), vg.unsqueeze(0)
            ).squeeze(0)
        attn_out = out.transpose(0, 1)
        q_all[h0:h1] = attn_out.cpu() if cpu_activations else attn_out
        del out, attn_out, qg, kg, vg
    del k_all, v_all

    # 3) gate, output projection, residual add, then the MLP: per token.
    promoted_attn = None
    promoted_mlp = None
    mlp_pending = []  # only used if the attention add itself promotes (never in practice)
    for modality, a, b in _slices(group_sizes, tokens):
        d = _ChunkDispatcher(modality, len(group_sizes))
        idx = perm[a:b]
        o = q_all[:, idx.cpu() if cpu_activations else idx].transpose(0, 1).to(dev)
        if g_all is not None:
            o = o * torch.sigmoid(g_all[a:b].unsqueeze(-1))
        o = o.reshape(-1, hq * hd).to(bf16)
        o = attn.linear_proj(o, modality_dispatcher=d)
        if layer.post_norm:
            o = layer.attn_post_norm(o, modality_dispatcher=d)
        if cpu_activations:
            o = o.cpu()
        promoted_attn = _residual_add(hidden, promoted_attn, a, b, o)
        del o
        if promote_before_mlp:
            continue
        if promoted_attn is not None:
            mlp_pending.append((modality, a, b))
            continue
        m = layer.mlp(hidden[a:b], d)
        if layer.post_norm:
            m = layer.mlp_post_norm(m, modality_dispatcher=d)
        promoted_mlp = _residual_add(hidden, promoted_mlp, a, b, m)
        del m
    del q_all, g_all

    if promote_before_mlp:
        torch.cuda.empty_cache()
        if promoted_attn is not None:
            hidden = promoted_attn
        if log and layer_idx == 0:
            _log_memory("after layer 0 attention residual")
        if hidden.dtype != torch.float32:
            hidden = hidden.to(torch.float32)
        for modality, a, b in _slices(group_sizes, tokens):
            d = _ChunkDispatcher(modality, len(group_sizes))
            m = layer.mlp(hidden[a:b].to(dev), d)
            if layer.post_norm:
                m = layer.mlp_post_norm(m, modality_dispatcher=d)
            if cpu_activations:
                m = m.cpu()
            hidden[a:b].add_(m)
            del m
        if log and layer_idx == 0:
            _log_memory("after layer 0 MLP")
        return hidden.cpu() if cpu_activations else hidden

    if promoted_attn is not None:
        hidden = promoted_attn
        for modality, a, b in mlp_pending:
            d = _ChunkDispatcher(modality, len(group_sizes))
            m = layer.mlp(hidden[a:b], d)
            if layer.post_norm:
                m = layer.mlp_post_norm(m, modality_dispatcher=d)
            promoted_mlp = _residual_add(hidden, promoted_mlp, a, b, m)
            del m
    if promoted_mlp is not None:
        hidden = promoted_mlp
    return hidden


def _layer_forward_boxed(layer, hidden_box, *args, **kwargs):
    hidden = hidden_box[0]
    hidden_box[0] = None
    return _layer_forward(layer, hidden, *args, **kwargs)


def lowmem_forward(self, x, coords_mapping, modality_mapping, varlen_handler, local_attn_handler):
    """Drop-in for ``Transformer.forward``; eager, slice by slice."""
    from inference.infra.distributed import psm
    from inference.infra.parallelism.context_parallel import ulysses_scheduler
    from inference.model import magi2_refiner as R

    direct_source = not isinstance(x, torch.Tensor)
    if direct_source and not all(hasattr(x, name) for name in ("gather", "materialize")):
        raise TypeError(f"Unsupported refiner input type: {type(x).__name__}")
    if psm.get_world_size("cp") > 1:
        # Context-parallel runs already hold 1/cp of the sequence per rank.
        if direct_source:
            x = x.materialize()
        return self._magi2_stock_forward(
            x, coords_mapping, modality_mapping, varlen_handler, local_attn_handler
        )

    reduce_32gb = os.environ.get("MAGI2_REFINER_32GB", "0") == "1"
    tokens = max(1, _int_env("MAGI2_REFINER_LOWMEM_TOKENS", 4096 if reduce_32gb else 16384))
    heads = _int_env("MAGI2_REFINER_LOWMEM_HEADS", 8)
    log = reduce_32gb or os.environ.get("MAGI2_REFINER_LOWMEM_LOG", "0") == "1"
    if log:
        torch.cuda.synchronize()
        if not reduce_32gb:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

    if not direct_source:
        x = ulysses_scheduler().dispatch(x)
    coords_mapping = ulysses_scheduler().dispatch(coords_mapping)
    modality_mapping = ulysses_scheduler().dispatch(modality_mapping)
    cp_split_sizes = ulysses_scheduler().cp_split_sizes

    dispatcher = R.ModalityDispatcher(modality_mapping, 3)
    perm = dispatcher.permute_mapping
    group_sizes = [int(s) for s in dispatcher.group_size.tolist()]
    n_tok = x.shape[0]
    cfg = self.config
    pre = self.pre_adapter
    post = self.post_adapter

    probe = self.block.layers[0].attention.linear_qkv.weight
    stream_layers = os.environ.get("MAGI2_REFINER_STREAM_LAYERS") == "1"
    refiner_backup = getattr(self, "_roundtrip_cpu_backup", None)
    refiner_ssd = getattr(self, "_refiner_ssd_store", None)
    if stream_layers and refiner_backup is None and refiner_ssd is None:
        raise RuntimeError("MAGI2_REFINER_STREAM_LAYERS=1 requires refiner roundtrip offload or SSD storage")
    if probe.device != x.device and not stream_layers:
        raise RuntimeError(
            "MAGI2_REFINER_LOWMEM=1 needs the refiner weights on the GPU "
            f"(found {probe.device}); run with MAGI_COMPILE_COMPILE_MODE=NONE"
        )
    if stream_layers:
        if refiner_ssd is not None:
            self.pre_adapter.to(x.device)
            self.post_adapter.to(x.device)
            for layer_idx, layer in enumerate(self.block.layers):
                refiner_ssd.park(layer, f"block.layers.{layer_idx}")
            refiner_ssd.load(self.block.layers[0], "block.layers.0", x.device)
        else:
            for layer_idx in range(1, len(self.block.layers)):
                _park_refiner_layer_cpu(
                    self.block.layers[layer_idx], refiner_backup, f"block.layers.{layer_idx}"
                )
            self.block.layers[0].to(x.device)
        torch.cuda.empty_cache()

    rope = pre.rope(coords_mapping)
    sin_emb, cos_emb = rope.tensor_split(2, -1)

    # Pre-adapter: embed per modality, straight into the sorted bf16 stream.
    embedders = (
        (pre.video_embedder, pre.config.video_in_channels),
        (pre.audio_embedder, pre.config.audio_in_channels),
        (pre.text_embedder, pre.config.text_in_channels),
    )
    hidden = torch.empty(n_tok, pre.config.hidden_size, dtype=cfg.params_dtype, device=x.device)
    for modality, a, b in _slices(group_sizes, tokens):
        embedder, channels = embedders[modality]
        # stock: zeros(dtype=x.dtype)[mask] = embedder(...), then .to(params_dtype)
        if direct_source:
            source = x.gather(perm[a:b], channels)
            hidden[a:b] = embedder(source).to(x.dtype)
            del source
        else:
            hidden[a:b] = embedder(x[perm[a:b], :channels]).to(x.dtype)
    if reduce_32gb:
        _log_memory("after pre-adapter")

    hidden_box = [hidden]
    del hidden
    for layer_idx, layer in enumerate(self.block.layers):
        hidden_box[0] = _layer_forward_boxed(
            layer, hidden_box, cos_emb, sin_emb, perm, group_sizes, local_attn_handler,
            cp_split_sizes, tokens, heads, promote_before_mlp=reduce_32gb,
            layer_idx=layer_idx, log=log,
        )
        if reduce_32gb and layer_idx in (1, len(self.block.layers) - 1):
            _log_memory(f"after layer {layer_idx}")
        if stream_layers:
            if refiner_ssd is not None:
                refiner_ssd.park(layer, f"block.layers.{layer_idx}")
                if layer_idx + 1 < len(self.block.layers):
                    refiner_ssd.load(
                        self.block.layers[layer_idx + 1], f"block.layers.{layer_idx + 1}", x.device
                    )
            else:
                _park_refiner_layer_cpu(layer, refiner_backup, f"block.layers.{layer_idx}")
                if layer_idx + 1 < len(self.block.layers):
                    self.block.layers[layer_idx + 1].to(x.device)
            torch.cuda.empty_cache()

    # Post-adapter: final norm + projection per modality, written un-permuted.
    hidden = hidden_box[0]
    del hidden_box
    x_out = torch.zeros(
        n_tok,
        max(post.config.video_in_channels, post.config.audio_in_channels),
        device=x.device if os.environ.get("MAGI2_REFINER_CPU_ACTIVATIONS") == "1" else hidden.device,
        dtype=hidden.dtype,
    )
    heads_out = (
        (post.final_norm_video, post.final_linear_video, post.config.video_in_channels),
        (post.final_norm_audio, post.final_linear_audio, post.config.audio_in_channels),
    )
    for modality, a, b in _slices(group_sizes, tokens):
        if modality >= len(heads_out):
            continue
        norm, linear, channels = heads_out[modality]
        y = linear(norm(hidden[a:b].to(device=norm.weight.device, dtype=norm.weight.dtype)))
        x_out[perm[a:b], :channels] = y.to(x_out.dtype)
        del y
    del hidden

    x_out = ulysses_scheduler().undispatch(x_out)
    if log:
        torch.cuda.synchronize()
        print(
            f"[magi2 refiner lowmem] forward tokens={n_tok} slice={tokens} heads={heads} "
            f"time={time.perf_counter() - t0:.2f}s "
            f"peak_alloc={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB "
            f"peak_reserved={torch.cuda.max_memory_reserved() / 2**30:.2f}GiB",
            flush=True,
        )
    return x_out


def install(transformer_cls) -> None:
    """Route ``Transformer.forward`` to the low-memory path (stock one kept)."""
    if getattr(transformer_cls, "_magi2_stock_forward", None) is None:
        transformer_cls._magi2_stock_forward = transformer_cls.forward
        transformer_cls.forward = lowmem_forward
