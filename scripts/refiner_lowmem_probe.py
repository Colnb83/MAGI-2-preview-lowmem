#!/usr/bin/env python
"""Probe for the low-memory refiner forward (MAGI2_REFINER_LOWMEM=1).

Loads ONLY the refiner (no preview model, no text encoder) and feeds it the
same inputs the engine builds in ``evaluate_magi2_refiner_with_latent``.

  profile  stock forward, eager, at a reduced size: peak memory per sub-module
  exact    stock forward twice + low-memory forward on identical inputs
  run      low-memory forward(s) at the requested size: time and peak memory
  decode   turbo-VAE decode of a latent of the requested size

Run inside the image with MAGI2_REFINER_LOWMEM=1 (the stock forward stays
reachable as ``Transformer._magi2_stock_forward``).
"""

import argparse
import json
import os
import time

import torch

GiB = 2**30


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["profile", "exact", "run", "decode"])
    p.add_argument("--config", default="configs/local/1gpu_refiner.json")
    p.add_argument("--preview", default=None, help="preview_NNN.pt from MAGI2_PREVIEW_CACHE_DIR")
    p.add_argument("--preview-frames", type=int, default=32)
    p.add_argument("--preview-hw", type=int, nargs=2, default=[32, 56])
    p.add_argument("--target-hw", type=int, nargs=2, default=[68, 120], help="refiner latent H W")
    p.add_argument("--text-tokens", type=int, default=512)
    p.add_argument("--forwards", type=int, default=2)
    p.add_argument("--layers", type=int, default=3, help="profile: layers to hook")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--latent", default=None, help="decode: latent .pt (default random)")
    p.add_argument("--out", default=None, help="write results as JSON")
    p.add_argument("--save-video", default=None, help="decode: save the decoded video here")
    return p.parse_args()


def build_inputs(args, config, device):
    """Mirror the engine: upsample the preview latent, add the refiner noise."""
    from inference.pipeline.inference_engine import EvalInput, ZeroSNRDDPMDiscretization
    from inference.pipeline.refiner_data_proxy import Magi2RefinerDataProxy

    ev = config.evaluation_config
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    if args.preview:
        cached = torch.load(args.preview, map_location="cpu")
        latent, context, context_null = cached["latent"], cached["context"], cached["context_null"]
        src = f"cached preview {args.preview} latent={tuple(latent.shape)}"
    else:
        h, w = args.preview_hw
        latent = torch.randn(1, 48, args.preview_frames, h, w, generator=g)
        context = torch.randn(1, args.text_tokens, 5120, generator=g)
        context_null = torch.randn(1, args.text_tokens, 5120, generator=g)
        src = f"synthetic preview latent={tuple(latent.shape)} text={args.text_tokens}"
    latent = latent.to(device=device, dtype=torch.float32)
    th, tw = args.target_hw
    latent = torch.nn.functional.interpolate(
        latent, size=(latent.shape[2] * 2 - 1, th, tw), mode="trilinear", align_corners=True
    )
    if ev.magi2_refiner_noise_value != 0:
        noise = torch.randn(latent.shape, generator=g).to(device)
        sigma = ZeroSNRDDPMDiscretization()(1000, do_append_zero=False, flip=True)[
            ev.magi2_refiner_noise_value
        ].to(device)
        latent = latent * sigma + noise * (1 - sigma**2) ** 0.5
    audio = torch.zeros(1, 0, 64, dtype=torch.float32, device=device)
    proxy = Magi2RefinerDataProxy(ev.magi2_refiner_data_proxy_config)

    def make(txt):
        txt = txt.to(device=device, dtype=torch.float32)
        return proxy.process_input(
            EvalInput(
                x_t=latent,
                audio_x_t=audio,
                audio_feat_len=torch.tensor([0]),
                txt_feat=txt,
                txt_feat_len=torch.tensor([txt.shape[1]]),
                ref_audio_feat=audio,
                ref_audio_feat_len=torch.tensor([0]),
                ref_video_feat=torch.empty_like(latent),
                ref_video_feat_len=torch.tensor([0]),
            )
        )

    return src, make, context, context_null, proxy


def load_refiner(config, device):
    from inference.infra.checkpoint.load_checkpoint import load_magi2_refiner

    t0 = time.perf_counter()
    model = load_magi2_refiner(config)
    if os.environ.get("MAGI2_REFINER_STREAM_LAYERS") == "1":
        from inference.common.offload_utils import OffloadMode, OffloadUtils

        OffloadUtils.setup(model, OffloadMode.ROUNDTRIP, device)
        OffloadUtils.load(model, device)
    else:
        model = model.to(device)
    model.eval()
    torch.cuda.synchronize()
    print(f"[probe] refiner on GPU in {time.perf_counter() - t0:.1f}s, "
          f"allocated={torch.cuda.memory_allocated() / GiB:.2f}GiB", flush=True)
    return model


def stat(a, b):
    d = (a.float() - b.float())
    return {
        "max_abs": d.abs().max().item(),
        "rms": d.pow(2).mean().sqrt().item(),
        "rel_l2": (d.norm() / b.float().norm()).item(),
        "ref_rms": b.float().pow(2).mean().sqrt().item(),
        "bit_identical": bool(torch.equal(a, b)),
    }


def mode_profile(args, model, make, context):
    """Stock forward in true eager mode with per-sub-module peak memory."""
    from inference.model import magi2_refiner as R

    events = []

    def track(name, fn):
        def wrapped(*a, **k):
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out = fn(*a, **k)
            torch.cuda.synchronize()
            events.append((name, before, torch.cuda.max_memory_allocated(), torch.cuda.memory_allocated()))
            return out
        return wrapped

    leaf = (R.MultiModalityRMSNorm, R.BaseLinear, torch.nn.Linear, R.ElementWiseFourierEmbed)
    for name, mod in model.named_modules():
        if not isinstance(mod, leaf):
            continue
        if name.startswith("block.layers."):
            if int(name.split(".")[2]) >= args.layers:
                continue
        mod.forward = track(name, mod.forward)
    R.flex_flash_attn_with_cp = track("ATTN flex_flash_attn_with_cp", R.flex_flash_attn_with_cp)
    R.apply_rotary_emb = track("ROPE apply_rotary_emb", R.apply_rotary_emb)
    R.swiglu7 = track("ACT swiglu7", R.swiglu7)
    for layer in model.block.layers:
        layer.mlp.activation_func = R.swiglu7

    inp = make(context)
    n_tok = inp[0].shape[0]
    stock_inp = inp if isinstance(inp[0], torch.Tensor) else (inp[0].materialize(), *inp[1:])
    stock = R.Transformer._magi2_stock_forward
    eager = getattr(stock, "_torchdynamo_orig_callable", None) or stock.__wrapped__
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out = eager(model, *stock_inp)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    unit = n_tok * 4096 * 2  # one bf16 activation
    print(f"[probe] profile tokens={n_tok} time={dt:.1f}s base_alloc={base / GiB:.2f}GiB "
          f"one_bf16_activation={unit / GiB:.3f}GiB out={tuple(out.shape)} {out.dtype}")
    print(f"{'sub-module':58s} {'before':>8s} {'peak':>8s} {'after':>8s}  (GiB above weights; x = bf16 activations)")
    rows = []
    for name, before, peak, after in events:
        rows.append({"name": name, "before": before - base, "peak": peak - base, "after": after - base})
        print(f"{name:58s} {(before - base) / GiB:8.2f} {(peak - base) / GiB:8.2f} {(after - base) / GiB:8.2f}"
              f"  peak={(peak - base) / unit:5.1f}x")
    top = max(rows, key=lambda r: r["peak"])
    print(f"[probe] profile peak: {top['name']} {top['peak'] / GiB:.2f}GiB = {top['peak'] / unit:.1f}x bf16 activation")
    print(torch.cuda.memory_summary(abbreviated=True))
    return {"tokens": n_tok, "unit_bytes": unit, "time_s": dt, "events": rows}


def _with_env(fn, **env):
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return fn()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def mode_exact(args, model, make, context):
    from inference.model import magi2_refiner as R

    assert hasattr(R.Transformer, "_magi2_stock_forward"), "run with MAGI2_REFINER_LOWMEM=1 or MAGI2_REFINER_32GB=1"
    inp = make(context)
    stock_inp = inp if isinstance(inp[0], torch.Tensor) else (inp[0].materialize(), *inp[1:])
    res = {"tokens": int(inp[0].shape[0])}
    outs = {}
    for tag, fn in (
        ("stock_a", lambda: model._magi2_stock_forward(*stock_inp)),
        ("stock_b", lambda: model._magi2_stock_forward(*stock_inp)),
        ("lowmem_a", lambda: model(*inp)),
        ("lowmem_b", lambda: model(*inp)),
        # One slice per modality and all heads in one attention call: the
        # low-memory code path with the stock call extents.
        ("lowmem_whole", lambda: _with_env(lambda: model(*inp),
                                           MAGI2_REFINER_LOWMEM_TOKENS=str(2**40),
                                           MAGI2_REFINER_LOWMEM_HEADS="0")),
        # Sliced per-token work, all heads together / whole sequence, head groups.
        ("lowmem_slices_only", lambda: _with_env(lambda: model(*inp), MAGI2_REFINER_LOWMEM_HEADS="0")),
        ("lowmem_heads_only", lambda: _with_env(lambda: model(*inp),
                                                MAGI2_REFINER_LOWMEM_TOKENS=str(2**40))),
    ):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        outs[tag] = fn().clone()
        torch.cuda.synchronize()
        res[tag] = {"time_s": time.perf_counter() - t0,
                    "peak_alloc_GiB": torch.cuda.max_memory_allocated() / GiB}
        print(f"[probe] {tag}: {res[tag]}", flush=True)
    stock = R.Transformer._magi2_stock_forward
    eager = getattr(stock, "_torchdynamo_orig_callable", None) or getattr(stock, "__wrapped__", None)
    if eager is not None and os.environ.get("PROBE_STOCK_EAGER", "1") == "1":
        outs["stock_eager"] = eager(model, *stock_inp).clone()
    pairs = [("stock_b", "stock_a"), ("lowmem_a", "stock_a"), ("lowmem_b", "lowmem_a"),
             ("lowmem_whole", "stock_a"), ("lowmem_slices_only", "lowmem_whole"),
             ("lowmem_heads_only", "lowmem_whole"), ("lowmem_a", "lowmem_whole")]
    if "stock_eager" in outs:
        pairs += [("stock_eager", "stock_a"), ("lowmem_a", "stock_eager"),
                  ("lowmem_whole", "stock_eager")]
    for a, b in pairs:
        res[f"{a}_vs_{b}"] = stat(outs[a], outs[b])
        print(f"[probe] {a} vs {b}: {res[f'{a}_vs_{b}']}", flush=True)
    return res


def mode_run(args, model, make, context, context_null):
    res = {"forwards": []}
    for i in range(args.forwards):
        inp = make(context if i % 2 == 0 else context_null)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out = model(*inp)
        torch.cuda.synchronize()
        r = {"tokens": int(inp[0].shape[0]), "time_s": time.perf_counter() - t0,
             "peak_alloc_GiB": torch.cuda.max_memory_allocated() / GiB,
             "peak_reserved_GiB": torch.cuda.max_memory_reserved() / GiB,
             "finite": bool(torch.isfinite(out).all()), "out_rms": out.float().pow(2).mean().sqrt().item()}
        res["forwards"].append(r)
        print(f"[probe] forward {i}: {r}", flush=True)
        del out, inp
    return res


def mode_decode(args, config, device):
    from inference.model.turbo_vaed import get_turbo_vaed

    ev = config.evaluation_config
    vae = get_turbo_vaed(ev.student_config, ev.student_ckpt, device, weight_dtype=torch.bfloat16)
    if args.latent:
        z = torch.load(args.latent, map_location=device)
    else:
        th, tw = args.target_hw
        z = torch.randn(1, 48, args.preview_frames * 2 - 1, th, tw, device=device)
    z = z.squeeze(0).to(torch.bfloat16).unsqueeze(0)
    res = {"latent": list(z.shape), "decodes": []}
    for i in range(args.forwards):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = vae.decode(z).float()
        torch.cuda.synchronize()
        r = {"time_s": time.perf_counter() - t0, "out": list(out.shape),
             "peak_alloc_GiB": torch.cuda.max_memory_allocated() / GiB,
             "peak_reserved_GiB": torch.cuda.max_memory_reserved() / GiB}
        res["decodes"].append(r)
        print(f"[probe] decode {i}: {r}", flush=True)
        if args.save_video:
            import imageio
            import numpy as np

            video = out.squeeze(0).permute(1, 2, 3, 0)
            video = video.float().mul(0.5).add(0.5).clamp(0, 1).mul(255).cpu().numpy().astype(np.uint8)
            os.makedirs(os.path.dirname(os.path.abspath(args.save_video)), exist_ok=True)
            imageio.mimwrite(args.save_video, video, fps=25, quality=8, output_params=["-loglevel", "error"])
            print(f"[probe] saved decode to {args.save_video}", flush=True)
        del out
    return res


def main():
    args = parse_args()
    from inference.pipeline.entry import build_config

    config = build_config(args.config, args.seed)
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    with torch.inference_mode():
        if args.mode == "decode":
            res = mode_decode(args, config, device)
        else:
            src, make, context, context_null, _ = build_inputs(args, config, device)
            print(f"[probe] inputs: {src} target_hw={args.target_hw}", flush=True)
            model = load_refiner(config, device)
            if args.mode == "profile":
                res = mode_profile(args, model, make, context)
            elif args.mode == "exact":
                res = mode_exact(args, model, make, context)
            else:
                res = mode_run(args, model, make, context, context_null)
    print(f"[probe] exit: max_memory_reserved={torch.cuda.max_memory_reserved() / GiB:.2f}GiB", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"mode": args.mode, "args": vars(args), "result": res}, f, indent=1)


if __name__ == "__main__":
    main()
