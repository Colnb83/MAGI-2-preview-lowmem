# MAGI-2-preview on one GPU: requirements and use

Measured on BigDog (RTX PRO 6000 Blackwell, 95.0 GiB usable per card), 26 Nov 2026.
Full numbers: `docs/PERF_LOG.md`.

## Requirements

| | Needed | Measured |
|---|---|---|
| GPU memory | one 96 GB card | 540p: 81.8 GiB allocated, 82.6 reserved by torch in the Docker image (87.5 reserved natively in ComfyUI). 1080p: the same preview peak; the refiner stage needs 54.8 GiB. A card that also carries 3.5 GiB of desktop works (87.5 GiB in use of 95.6). An 80 GB card does not fit. |
| Host RAM | 64 GB free suggested | not measured directly: the 52 GB text encoder is held in RAM and runs on the CPU, and the VAEs (about 3 GiB) wait there during denoising |
| Disk | 148 GB for 1080p, 135 GB for 540p | NVFP4 preview checkpoint 67 GiB, text encoder 52 GB, VAEs and audio 9 GB, refiner 13 GB (1080p only). The original 213 GB `preview/` weights are only needed to create the NVFP4 checkpoint. Docker image 41.5 GB (not needed for native ComfyUI). |
| Time, 100 steps | | 540p: 37 min (22 s/step). 1080p: 47 min. Two cards: 23 and 37 min. |

## Use (fish)

One clip (Docker image; `MAGI2_GPU` picks the card, default 0):

```fish
cd /home/colin/FASTSTORE/magi2/wt-integ
env MAGI2_GPU=1 scripts/run_local_1gpu.sh --resolution 540p --seed 42 --prompt-file prompts/fox_structured.json
env MAGI2_GPU=0 scripts/run_local_1gpu.sh --resolution 1080p --seed 42 --prompt-file prompts/fox_structured.json
```

Resident service, same HTTP API and port as the two-GPU one, so the `comfyui-magi2-api`
nodes and `scripts/magi2_client.py` work unchanged:

```fish
env MAGI2_GPU=1 scripts/serve_local_1gpu.sh --resolution 540p
scripts/serve_local_1gpu.sh --stop
```

Natively inside ComfyUI, without Docker: the `comfyui-magi2-native` node pack (its README
has the details).

## What makes it fit

All default-off switches; the launchers turn them on.

| Switch | Effect |
|---|---|
| `MAGI2_MOE_QUANT=nvfp4` + the pre-quantised checkpoint | experts at 4.5 bits: 57 GiB on the card instead of 108.7 GB in FP8 |
| `MAGI2_NO_DIST=1`, `configs/local/1gpu_*.json` | one process, cp=1, ep=1 |
| `MAGI_COMPILE_COMPILE_MODE=NONE` | eager blocks: about 3.6 GiB less than compiled, about 3% slower |
| `MAGI2_CFG_SEQUENTIAL=1` | cond and uncond as two forwards: peak 93.2 -> 84.6 GiB, same speed, result within the model's run-to-run noise |
| `MAGI2_VAE_OFFLOAD_MODE=roundtrip` | VAEs in host RAM while denoising: 2.8 GiB less |
| `MAGI2_PREVIEW_RELEASE_EXPERTS=1` (1080p) | preview experts dropped for the refiner, re-streamed for the next clip |
| `MAGI2_REFINER_LOWMEM=1` (1080p) | refiner forward in token slices and head groups: 54.8 GiB peak instead of running out of memory at over 92 GiB; about 30% slower per forward than the stock path at a size where both fit |
| `MAGI2_REFINER_32GB=1` (opt-in) | direct source inputs, preview non-expert parking, early fp32 residual promotion and 4096-token slices: **30.74 GiB peak reserved** in the real 1080p two-forward probe |
| `MAGI2_MOE_PREFETCH_LATE=1` (with prefetch) | experimental: release quantized tensors immediately after dequant and reuse staging buffers; two native ComfyUI 540p prompts peaked at **31.50 / 31.81 GiB reserved**, but the full consumer-profile preview produced noise. The same full 1080p schedule with `0` produced a recognizable fox. Keep this disabled unless the late path is independently revalidated |
| `MAGI2_REFINER_STREAM_LAYERS=1` (with refiner roundtrip) | stream dense refiner layers through the existing CPU backup, one at a time; native 1080p refiner peaks were **24.62 / 30.75 GiB reserved** |

## 32 GiB consumer profile

The full offline 100-preview + 5-refiner-step 1080p schedule passed with a recognizable fox at 30.8 GiB preview / 23.72 GiB refiner reserved memory. Use ordinary prefetch; `MAGI2_MOE_PREFETCH_LATE=1` caused noisy previews and is not part of this profile.

```fish
cd /home/colin/FASTSTORE/magi2/wt-integ
env MAGI2_MOE_CPU_OFFLOAD=1 MAGI2_MOE_PREFETCH=1 MAGI2_MOE_PREFETCH_LATE=0 \
  MAGI2_MOE_EXPERT_STORE=ram MAGI2_REFINER_32GB=1 MAGI2_REFINER_STREAM_LAYERS=1 \
  MAGI2_TURBO_VAE_OUTPUT_OFFLOAD=1 MAGI2_TURBO_VAE_TILE_HW="16 16" \
  MAGI2_TURBO_VAE_TILE_OVERLAP=16 MAGI2_LOG_HOST_RSS=1 \
  /home/colin/FASTSTORE/magi2/tools/gpu1x.sh 1 7200 \
  scripts/run_local_1gpu.sh --resolution 1080p --seed 42 \
  --num-inference-steps 100 --refiner-num-inference-steps 5 \
  --output output/runs/consumer_1080p --prompt-file prompts/fox_structured.json
```

For a smaller host-RAM footprint, change `MAGI2_MOE_EXPERT_STORE=ram` to `ssd` and optionally add `MAGI2_MOE_SSD_COLD=1` for cold-cache testing. SSD streaming is slower; the cold two-step 540p check used 52.0 GiB host RSS. The 128 GiB RAM profile peaked below that budget in the full offline run.

For native ComfyUI, start with `--disable-cuda-malloc`. Its default `cudaMallocAsync` backend grew reservations to 95 GiB and OOMed despite only 28.7 GiB live allocations; the Docker path uses PyTorch's native allocator and does not show that growth. For minimum VRAM, set `MAGI2_MOE_PREFETCH=0 MAGI2_MOE_EMPTY_CACHE=1`: the full native 100+5 1080p job produced a recognizable fox at **31.00 GiB allocated / 31.67 GiB reserved**, with 24.8 GiB after preview and a 28.94 GiB sampled device peak. Synchronous streaming is slower but avoids the extra prefetched expert layer.

## 22 GiB VRAM profile

Add these switches to the consumer profile:

```fish
env MAGI2_MOE_CPU_OFFLOAD=1 MAGI2_MOE_EXPERT_STORE=ram \
  MAGI2_PREVIEW_STREAM_LAYERS=1 MAGI2_MOE_PREFETCH=0 MAGI2_MOE_EMPTY_CACHE=1 \
  MAGI2_REFINER_32GB=1 MAGI2_REFINER_STREAM_LAYERS=1 MAGI2_REFINER_CPU_ACTIVATIONS=1 \
  MAGI2_REFINER_LOWMEM_HEADS=4 MAGI2_REFINER_LOWMEM_TOKENS=2048 \
  MAGI2_TURBO_VAE_OUTPUT_OFFLOAD=1 MAGI2_TURBO_VAE_TILE_HW="16 16" \
  MAGI2_TURBO_VAE_TILE_OVERLAP=16 \
  /home/colin/FASTSTORE/magi2/tools/gpu1x.sh 0 9000 \
  scripts/run_local_1gpu.sh --resolution 1080p --seed 42 \
  --num-inference-steps 100 --refiner-num-inference-steps 5 \
  --output output/runs/consumer_22gb --prompt-file prompts/fox_structured.json
```

`MAGI2_PREVIEW_STREAM_LAYERS=1` keeps only the active preview layer's non-expert weights on the GPU. `MAGI2_REFINER_CPU_ACTIVATIONS=1` holds Q/K/V and the FP32 residual in RAM and computes over slices. Full native and HTTP 100+5 runs produced recognizable foxes. The full native run peaked at **21.35 GiB allocated / 21.69 GiB reserved**; HTTP preview/refiner measurements were 10.9 / 19.09 GiB reserved. A further CPU-residual five-step refiner run reached **15.61 GiB allocated / 18.39 GiB reserved** and also produced a fox. This profile is much slower: the full runs took about 93 minutes.

The BF16 text encoder makes host RAM the next limit: the RAM-expert 22 GB profile reached about 131 GiB RSS. The all-SSD profile below removes that resident encoder and the preview/refiner CPU weight backups.

## 18 GiB VRAM / 32 GiB RAM SSD profile (validated)

This profile streams the original Qwen encoder, preview non-experts, refiner non-experts and routed experts directly from SSD. It does not substitute or quantize the text encoder. Prompt features can be reused through `MAGI2_TEXT_FEATURE_CACHE_DIR`; use a container path under `/workspace/magi2`, as shown here.

```fish
cd /home/colin/FASTSTORE/magi2/wt-integ
env MAGI2_GPU=0 MAGI2_MOE_CPU_OFFLOAD=1 MAGI2_MOE_EXPERT_STORE=ssd \
  MAGI2_MOE_SSD_LOOKAHEAD=0 MAGI2_MOE_FUSED_NVFP4=1 \
  MAGI2_MOE_PREFETCH=0 MAGI2_MOE_PREFETCH_LATE=0 MAGI2_MOE_EMPTY_CACHE=1 \
  MAGI2_PREVIEW_STREAM_LAYERS=1 MAGI2_PREVIEW_NONEXPERT_STORE=ssd \
  MAGI2_PREVIEW_RELEASE_ATTENTION=1 MAGI2_PREVIEW_CPU_ADAPTERS=1 \
  MAGI2_PREVIEW_PREADAPTER_BF16=1 \
  MAGI2_TEXT_ENCODER_SSD_STREAM=1 \
  MAGI2_TEXT_FEATURE_CACHE_DIR=/workspace/magi2/output/text_feature_cache \
  MAGI2_REFINER_32GB=1 MAGI2_REFINER_STREAM_LAYERS=1 \
  MAGI2_REFINER_NONEXPERT_STORE=ssd MAGI2_REFINER_CPU_ACTIVATIONS=1 \
  MAGI2_REFINER_LOWMEM_HEADS=4 MAGI2_REFINER_LOWMEM_TOKENS=2048 \
  MAGI2_TURBO_VAE_OUTPUT_OFFLOAD=1 MAGI2_TURBO_VAE_TILE_HW="16 16" \
  MAGI2_TURBO_VAE_TILE_OVERLAP=16 MAGI2_LOG_HOST_RSS=1 \
  /home/colin/FASTSTORE/magi2/tools/gpu1x.sh 0 14400 \
  scripts/run_local_1gpu.sh --resolution 1080p --seed 42 \
  --num-inference-steps 100 --refiner-num-inference-steps 5 \
  --output output/runs/consumer_18gb_final_1080_full
```

The streamed encoder was bit-identical to the resident BF16 encoder on 8-token and 1024-token CPU comparisons. Its measured peak RSS was **5.88 GiB**, versus **46.67 / 47.79 GiB** for those resident comparisons. Cache hits were also bit-identical. The full two-step 540p all-SSD job completed with valid media, **9.3 GiB RSS after decode** and **11.8 GiB reserved after denoise** (`output/runs/engine_all_ssd_2step/sample_000.mp4`).

`MAGI2_MOE_FUSED_NVFP4=1` decodes packed weights inside the existing MoE tiles instead of materializing three BF16 expert banks. It was bit-identical to dequantize-then-run on the routed synthetic probe. With that kernel, single-layer lookahead, `MAGI2_PREVIEW_RELEASE_ATTENTION=1` and `MAGI2_PREVIEW_CPU_ADAPTERS=1`, a clean one-step 540p job measured **16.04 GiB physical GPU memory**, **15.2 GiB reserved**, and **10.1 GiB peak RSS** (`output/runs/engine_fused_preadapter_clean/sample_000.mp4`). `MAGI2_PREVIEW_PREADAPTER_BF16=1` avoids the full FP32 pre-adapter output before the block's existing BF16 cast. A complete 1+1-step 1080p job also passed, with an **8.79 GiB refiner peak** and valid 1920x1088 media (`output/runs/engine_all_ssd_1080_1plus1/sample_000.mp4`).

The complete **100-preview + 5-refiner-step 1080p schedule passed** with a recognizable fox in **8732.4 s (145.5 min)**. Physical GPU 0 use peaked at **17413 MiB (17.0049 GiB)** across 1756 five-second samples, and process RSS peaked at **28.9 GiB**. Preview, final-refiner and post-VAE reserved peaks were **16.6 / 9.69 / 16.1 GiB**. The H.264 output is 1920x1088, 249 frames and 10 seconds with 44.1 kHz stereo AAC: `output/runs/consumer_18gb_final_1080_full/sample_000.mp4`. This took about 3x the 2909.1 s full 32 GiB HTTP job, although the launch paths differ; the lower memory footprint costs substantial SSD traffic and latency.

`MAGI2_PREVIEW_NONEXPERT_STORE=ssd` currently rejects `MAGI2_ADAPTER`; use the RAM non-expert store for adapter work. Keep `MAGI2_MOE_PREFETCH_LATE=0`. SSD streaming trades substantial disk traffic and latency for the lower memory footprint.

## Experimental CPU-resident experts

`MAGI2_MOE_CPU_OFFLOAD=1` keeps the routed NVFP4 codes and scales in host RAM and copies each expert tensor to the GPU immediately before the existing dequantisation kernel. Non-expert weights stay on the GPU. `MAGI2_MOE_PREFETCH=1` enables double-buffered next-layer staging on a separate CUDA copy stream; without it, staging remains synchronous. Neither mode uses a hot-expert cache. CPU offload requires `MAGI2_PREVIEW_OFFLOAD_MODE=gpu`; use `MAGI2_PREVIEW_RELEASE_EXPERTS=1` for the refiner. `MAGI2_MOE_OFFLOAD_PIN=1` additionally pins the complete offloaded expert store, which can improve host-to-device copies but reserves substantially more RAM.

CPU-side synthetic load/release/reload and a real layer-19 `W_down` repack passed. A real-weights, four-step 540p run completed on GPU 1 (`output/runs/cpu_experts_smoke_v4/sample_000.mp4`, valid 896x512 video and stereo audio): 10.5 GB allocated / 15.0 GB reserved after init, and 10.6 / 27.0 GB after denoising, against 67.5 / 72.0 GB after init in resident mode. Steps 3 and 4 took 34.03 and 32.50 s with route dumping enabled; this short instrumented run is not a controlled 100-step performance comparison. Both one-GPU launchers forward the offload variables, and defaults leave resident mode unchanged.

The focused `scripts/nvfp4_probe.py prefetch` check passed in pinned and unpinned modes: 18/18 staged tensors were bit-exact against the CPU reference, with at most two layers resident. Five-step real-weights prefetch runs also completed with valid media and the expected 350 hits / 10 first-layer misses. Steps 3-5 were 31.76 / 30.19 / 29.35 s unpinned and 32.14 / 30.42 / 29.45 s pinned; post-denoise torch memory was 12.2 GB allocated / 30.4 GB reserved. Unpinned is preferred because speed was tied and RSS was 109.0 rather than 118.8 GB.

The 100-step unpinned-prefetch run completed with valid media in 46 min 28 s: 26.91 s/step median for steps 3-100, 12.2 GB allocated / 30.8 GB reserved after denoise, and 7000 hits / 200 expected misses. The two-clip 1080p run also completed with valid 1920x1088 video and stereo audio. Each clip released 57.0 GiB of preview experts for the refiner; clip 2 reloaded them in 16.2 s and generated successfully. The HTTP service has passed repeated 540p jobs and a 1080p job. To repeat the synchronous smoke:

```fish
cd /home/colin/FASTSTORE/magi2/wt-integ
env MAGI2_MOE_CPU_OFFLOAD=1 /home/colin/FASTSTORE/magi2/tools/gpu1x.sh 0 1200 scripts/run_local_1gpu.sh --resolution 540p --seed 42 --num-inference-steps 3 --output output/runs/cpu_experts_smoke
```

## SSD-backed experts and memory planning

`MAGI2_MOE_EXPERT_STORE=ssd` replaces the full host-side expert copy with lazy safetensors layer reads. It requires `MAGI2_MOE_CPU_OFFLOAD=1` and the pre-quantized checkpoint, currently supports `ep_size=1`, and uses the existing two-layer scheduler even if `MAGI2_MOE_PREFETCH=0`. `MAGI2_MOE_SSD_COLD=1` applies `POSIX_FADV_DONTNEED` after each layer read for cold-cache validation.

A real cold two-step 540p run completed with valid video/audio: 52.0 GB host RSS and 12.2 GB allocated / 29.6 GB reserved after denoise, with steps of 65.31 and 55.27 s. This is slower than RAM streaming but leaves the full expert store off host RAM. Repeat with:

```fish
env MAGI2_LOG_HOST_RSS=1 MAGI2_MOE_CPU_OFFLOAD=1 MAGI2_MOE_EXPERT_STORE=ssd MAGI2_MOE_SSD_COLD=1 MAGI2_MOE_OFFLOAD_PIN=0 /home/colin/FASTSTORE/magi2/tools/gpu1x.sh 1 1800 scripts/run_local_1gpu.sh --resolution 540p --seed 42 --num-inference-steps 2 --output output/runs/engine_ssd_repeat
```

`scripts/plan_engine.py` reads the quant manifest and compares resident, RAM and SSD plans against explicit budgets. The default 32 GiB VRAM / 128 GiB RAM profile selects RAM prefetch; SSD is selected when host RAM is insufficient. These are estimates until validated with `MAGI2_LOG_HOST_RSS=1`:

```fish
/home/colin/anaconda3/bin/python scripts/plan_engine.py /home/colin/FASTSTORE/magi2/ckpt-nvfp4/preview/nvfp4_manifest.json
/home/colin/anaconda3/bin/python scripts/plan_engine.py /home/colin/FASTSTORE/magi2/ckpt-nvfp4/preview/nvfp4_manifest.json --mode ssd --json
/home/colin/anaconda3/bin/python scripts/plan_engine.py /home/colin/FASTSTORE/magi2/ckpt-nvfp4/preview/nvfp4_manifest.json --no-prefetch
```

## VAE memory controls

`MAGI2_TURBO_VAE_OUTPUT_OFFLOAD=1` uses TurboVAE's existing temporal-window CPU output path. `MAGI2_TURBO_VAE_TILE_HW="16 16"` additionally decodes spatial tiles with a default 16-latent-pixel halo (`MAGI2_TURBO_VAE_TILE_OVERLAP` overrides), crops the core, and assembles output on the CPU. Both are default-off. Tiling implies output offload and changes only TurboVAE, not the Wan decoder. Coordinate/assembly tests and a random-weight architecture smoke pass. A real-checkpoint CPU comparison used 2x2 tiles on a non-divisible latent: halo 2 differed by 0.0094 relative L2, while halos 4, 8 and 16 were bit-exact. In the final native 1080p run, two clips peaked at 30.75 / 23.22 GiB reserved and host RSS peaked at 127.6 GiB, within the consumer budget.



`MAGI2_MOE_DUMP_CALLS=0,1,2` captures multiple forward calls instead of the single `MAGI2_MOE_DUMP_CALL`; `MAGI2_MOE_DUMP_ROUTES_ONLY=1` omits `x_heads` and saves only the much smaller routing tensors. Defaults retain the original single-call dump with activations. Capture adjacent denoising steps on the next GPU run:

```fish
env MAGI2_MOE_DUMP_DIR=output/route_overlap MAGI2_MOE_DUMP_CALLS=1,2,3 MAGI2_MOE_DUMP_ROUTES_ONLY=1 /home/colin/FASTSTORE/magi2/tools/gpu1x.sh 0 900 scripts/run_local_1gpu.sh --resolution 540p --seed 42 --num-inference-steps 4 --output output/runs/route_overlap
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /home/colin/anaconda3/bin/python scripts/nvfp4_probe.py routes --dump-dir output/route_overlap --json output/route_overlap.json
```

The analyzer reports used-expert coverage, hot-set skew, Jaccard overlap for every earlier/later call pair, and the fraction of later routes covered by an earlier call's hot set. Route coverage is not a direct PCIe byte saving: every uncached expert used by even one token still needs its weights.

## Text encoder memory options

The text encoder is Qwen3.5-27B and MAGI consumes the unnormalized residual from block 61 (`hidden_states[-3]`), with 5,120 channels. Smaller Qwen3.5 models have different widths and representation spaces, so they are not compatible drop-in alternatives. The existing CPU and GPU-then-unload BF16 paths remain the numerical reference.

`MAGI2_TEXT_ENCODER_SSD_STREAM=1` now provides an exact low-RAM alternative. It loads the embedding plus one original decoder layer at a time, reuses Qwen's own attention/recurrent implementation and stops at the same unnormalized residual. Shard mappings are closed after each read so touched pages do not accumulate in process RSS. It supports both the host Transformers 5.15 runtime and the Docker image's 5.5 runtime. `MAGI2_TEXT_FEATURE_CACHE_DIR=<directory>` enables atomic, persistent per-prompt feature caching, including the repeated negative prompt.

A possible future optional CPU quant is `cyberenchanter/Qwen3.5-27B-bnb-4bit` (about 16.7 GiB), but bitsandbytes is not in the Docker runtime and its hidden-state output has not been validated. Official FP8 is about 28.8 GiB and needs accelerator support to avoid BF16 dequantization. GGUF does not expose the required intermediate residual without native runtime work. Do not substitute an encoder without checking token/offset identity, block-61 feature error, resources and paired generation.

A separate exact optimization is implemented behind `MAGI2_TEXT_ENCODER_DIRECT_TAP=1`: a forward hook captures only the requested block instead of retaining all hidden-state outputs. A synthetic hook test and a real BF16 Qwen CPU comparison passed bit-for-bit (`output/text_encoder_direct_tap_cpu.json`: shape `[1,16,5120]`, max absolute difference 0). This can avoid up to about 4.34 GiB of hidden-state retention at the 7,000-token limit. Full 1080p consumer and resident runs also produced bit-identical conditional and null embeddings for the structured fox prompt; long-prompt memory remains to be measured.

## Not tested

- Image-to-video on one card.
- Cards other than the RTX PRO 6000 Blackwell.
