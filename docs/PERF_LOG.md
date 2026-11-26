# Performance log: MAGI-2-preview on 2x RTX PRO 6000 Blackwell (sm_120)

Host `BigDog`: 2x RTX PRO 6000 Blackwell Server Edition (96 GB), Threadripper 7970X, 377 GB
RAM, weights on NVMe (`/home/colin/FASTSTORE/magi2/ckpt`). Image
`sandai/magi-2-preview@sha256:a8178524...` (the digest the fork was tested on).
Reference clip: 540p, 10 s, seed 42, `prompts/fox_structured.json`.

Conventions:
- **s/step** is the median wall time of denoising steps 3 onward, taken from the arrival
  time of each tqdm update on the host (not tqdm's own running average).
- **Clip time** is launcher wall time, container start to exit (load, text encode, denoise,
  decode, save).
- **Peak GB** is the maximum `nvidia-smi` `memory.used` per GPU sampled every 2 s, in GiB. It
  includes about 0.1 GiB (GPU 0) and 3.3 to 3.6 GiB (GPU 1) held by the desktop session.
  Where the run printed it, `torch` peak reserved on rank 0 is given in Notes.
- Clips are in `/home/colin/FASTSTORE/magi2/clips/`. Visual quality is for the user to judge.

| Date | Change | Env / flags | s/step | Clip time | Peak GB (GPU0 / GPU1) | Kernel rel. error | Clip file | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-11-25 | none (a57d152), no-weights smoke | `SKIP_LOAD_MODEL=1 MAGI2_FAKE_TEXT_ENCODER=1`, 2 steps | n/a (2 steps) | 6 min 11 s | 82.9 / 85.9 | n/a | not kept (noise) | Exit 0; 896x512, 12.5 fps, 10 s, with audio track. First step 166 s (cold compile cache). |
| 2026-11-25 | none (a57d152), no-weights smoke | same, 5 steps | 12.2 to 12.5 (steps 2 to 5) | 5 min 30 s | 83.3 / 85.7 | n/a | not kept (noise) | Synthetic weights; step times are not comparable with real weights for the MoE path. |
| 2026-11-26 | **baseline**, none (a57d152) | defaults, 100 steps (`OMP_NUM_THREADS=16`) | **12.58** (mean 12.50, min 11.99, max 13.10) | **24 min 58 s** | **83.3 / 86.4** | n/a | `baseline_100.mp4` | Denoise 21 min 59 s; step 1 81.5 s (warm compile cache). Weight streaming 60.5 s, text encode 40.3 s (CPU), decode 48.6 s. torch peak reserved 82.0 GB (rank 0). Audio mean -43.4 dB, max -22.0 dB (not silent). Step time drifted upward during the run: median 12.10 s over steps 3 to 40, 12.46 s over 41 to 60, 12.8 s over 61 to 100; cause not established. A 1.5 TB file deletion on the same NVMe ran during step 63, after the drift had started. |
| 2026-11-26 | per-step profiler (branch `perf/profile`, d9c7a79), real weights | `MAGI2_PROFILE=1`, 5 steps | 13.15 (steps 3 to 5: 12.98 to 13.24) | 4 min 37 s | 83.3 / 86.5 | n/a | `profile_real_5step.mp4` (5 steps, not a quality clip) | Breakdown below. torch peak reserved 81.99 GB (rank 0), 81.31 GB (rank 1). 13.15 s is 0.57 s above the baseline median; the baseline's own first 40 steps ran at 12.10 s, so profiling overhead on real weights is at most about 1 s per step and is not separated from run-to-run drift. |
| 2026-11-26 | none (a57d152), step-count sweep | `--num-inference-steps 50` | 12.42 (min 12.05, max 13.34) | 14 min 1 s | 83.3 / 86.8 | n/a | `steps_50.mp4` | Denoise 11 min 26 s, step 1 76.7 s, text encode 27.5 s. Audio mean -40.7 dB, max -15.4 dB. Same seed and prompt as the baseline; quality is for the user to judge against `baseline_100.mp4`. |
| 2026-11-26 | none (a57d152), step-count sweep | `--num-inference-steps 32` | 12.41 (min 12.27, max 12.82) | 9 min 53 s | 83.3 / 86.4 | n/a | `steps_32.mp4` | Denoise 7 min 31 s, step 1 65.3 s, text encode 24.9 s. Audio mean -40.8 dB, max -15.3 dB. |
| 2026-11-26 | **NVFP4 expert storage** (branch `feat/nvfp4`, c72eed6), quantised at load, compute still bf16 | `MAGI2_MOE_QUANT=nvfp4`, 100 steps | **11.71** (min 11.31, max 12.31) | **23 min 18 s** | **60.6 / 64.2** | MoE output vs bf16 reference on real weights with REAL activations and routing (7 layers, captured at denoising step 2): NVFP4 7.2 to 12.6 %, FP8 2.3 to 3.6 %, bf16 Triton kernel itself 0.35 to 0.39 %; weight error NVFP4 9.3 to 9.5 %, FP8 2.62 % | `nvfp4_100.mp4` | Denoise 20 min 23 s, step 1 62.2 s. Weight streaming incl. quantisation 44.0 s, text encode 42.1 s, decode 55.6 s. torch after load 41.8 GB allocated (FP8: 64.5), peak reserved 59.3 GB (FP8: 82.0). Audio mean -43.5 dB, max -26.0 dB (not silent). Against the baseline: 0.87 s/step faster (FP8 to bf16 conversion replaced by a faster NVFP4 dequant) and about 22.5 GiB less per GPU. Quality versus `baseline_100.mp4` is for the user to judge; the weights carry about 3.5 times the FP8 rounding error. |
| 2026-11-26 | NVFP4, loaded from the **pre-quantised checkpoint** `ckpt-nvfp4/` (`scripts/quantize_nvfp4.py`, MSE block scales), entry launcher (branch `feat/nvfp4`, b1c13f9) | `MAGI2_MOE_QUANT=nvfp4`, 3 steps | 11.91 (one step) | 4 min 12 s | 60.6 / 63.4 | weight error 8.13 to 8.39 % (mean 8.17 %) | not kept (3 steps) | Weight streaming 9.5 s (FP8 from bf16: 60.5 s; NVFP4 quantise-at-load: 44.0 s with amax scales, 137 s with MSE scales). Checkpoint: 71.83 GB in 39 shards, written in 5 min 33 s. |
| 2026-11-26 | **End to end from ComfyUI**: isolated ComfyUI 0.46.0 `/prompt` -> node pack -> MAGI-2 service (branch `integration`, 6f4178e) with NVFP4 from the pre-quantised checkpoint | service `MAGI2_MOE_QUANT=nvfp4`, node: 100 steps, seed 42, fox prompt, lossless | about 11.7 (service's per-step reports, 11.4 to 12.2) | ComfyUI prompt 23 min 53 s (service job 23 min 47 s); service ready 14.5 s after start | 60.6 / 63.6 | as the row above | `nvfp4_ckpt_comfyui_100.mp4` (service original), `nvfp4_ckpt_comfyui_100_comfy_saved.mp4` (ComfyUI SaveVideo) | Text encode 14.6 s, first decode 116 s. Both files 896x512, 12.5 fps, 125 frames, 10.0 s, AAC 44.1 kHz stereo; audio mean -42.0 dB, max -21.5 dB. ComfyUI checkout unchanged (`git status` identical before and after). Repeated at 4 steps on the final head 840eea1: passed (prompt 196 s). |
| 2026-11-26 | text encoder threads (brief task 1), NVFP4 from checkpoint, 2 steps each, alternating | `OMP_NUM_THREADS=16` vs `32` | n/a | n/a | n/a | n/a | not kept | Text encode: 16 threads 15.7 s and 23.0 s; 32 threads 26.7 s and 11.8 s. Not distinguishable: the run-to-run spread (12 to 42 s over all runs tonight, which include loading the 56 GB encoder) is larger than any thread effect. |
| 2026-11-26 | NVFP4 checkpoint, orangutan prompt (`prompts/orangutan_rollercoaster.json`), 2 GPUs | `MAGI2_MOE_QUANT=nvfp4`, 540p, 100 steps | 11.91 | 23 min 6 s | 61.2 / 64.2 | n/a | `orangutan_rollercoaster.mp4` | Audio mean -29.5 dB. |
| 2026-11-26 | **1080p**, NVFP4 checkpoint, 2 GPUs, entry launcher (first 1080p run on this host) | `MAGI2_MOE_QUANT=nvfp4`, `--resolution 1080p`, 100 preview + 5 refiner steps | 11.57 (preview) | **36 min 35 s** | **89.1 / 94.6** | n/a | `orangutan_rollercoaster_1080p.mp4` | 1920x1088, 25 fps, 249 frames. Preview denoise 21 min 9 s, refiner 8 min 16 s, decode 6 min 0 s. Preview experts released for the refiner (28.5 GiB per rank) as in the FP8 flow. GPU 1 peaked within 1 GiB of the card during the refiner. Audio mean -29.6 dB. |
| 2026-11-26 | **single GPU** (GPU 0, one process, cp=1 ep=1, branch `exp/1gpu-nvfp4`), NVFP4 checkpoint, 540p | compiled (default) | n/a | n/a | 95.0 / - | n/a | none | Out of memory on denoising step 2 (92.7 GiB allocated, 5.3 GiB more requested). |
| 2026-11-26 | same, eager | `MAGI_COMPILE_COMPILE_MODE=NONE`, 3 steps | 21.4 to 22.3 | 2 min 19 s (3 steps) | 95.0 / - (torch peak 93.2 GiB allocated) | n/a | `onegpu_nvfp4_eager_3step.mp4` | Works on one card with under 1 GiB spare; about half the 2-GPU speed. 70.3 GB allocated after load. |
| 2026-11-26 | single GPU, **1080p**, eager, 4 preview steps | experts released before the refiner; and, second attempt, whole preview and VAEs parked in RAM (`MAGI2_PREVIEW_OFFLOAD_MODE=roundtrip`) | 19.1 to 22.1 (preview) | n/a | 95.0 / - | n/a | none | Preview stage completes both times. The refiner runs out of memory on its first forward both times (87.6 and 92.9 GiB allocated), in its attention, even with only the 13.4 GB refiner on the card beforehand. 1080p does not fit one card with the current refiner attention. |
| 2026-11-26 | **sequential guidance** (`cd16eb7`): cond and uncond as two forwards. Single GPU (GPU 1, the desktop card), eager, NVFP4 checkpoint, 540p | `MAGI2_CFG_SEQUENTIAL=1 MAGI_COMPILE_COMPILE_MODE=NONE`, 3 steps | 21.2 to 21.5 | n/a (3 steps) | - / 89.7 (torch peak 84.64 GiB allocated, 85.45 reserved; packed forward: 93.18) | velocity vs the packed forward at 272p, relative L2: video 8.28e-3 and 7.84e-3, audio 4.93e-3 and 4.05e-3; two packed forwards differ by 7.66e-3 / 3.20e-3 | not kept | First single-card 540p run that fits beside the desktop (3.5 GiB). Same speed as packed. |
| 2026-11-26 | same + VAEs parked in RAM while denoising | + `MAGI2_VAE_OFFLOAD_MODE=roundtrip`, 3 steps | 20.3 to 21.1 | n/a | - / 86.8 (torch peak 81.81 GiB allocated, 82.63 reserved) | n/a | not kept | 2.8 GiB less; 67.5 GB allocated after load. Made the single-card default. |
| 2026-11-26 | **`scripts/run_local_1gpu.sh`** (`00c91b9`), 540p on GPU 1 | launcher defaults, 100 steps | **21.99** | **37 min 19 s** | **- / 87.45** (torch reserved 82.6) | n/a | `onegpu_540p_100.mp4` | Denoise 36 min 39 s. About 8 GiB spare on the desktop card. |
| 2026-11-26 | **memory-bounded refiner** (`d9c4934`), `MAGI2_REFINER_LOWMEM=1`: per-token work in 16,384-token slices, attention in groups of 8 heads | refiner only, 129,032 tokens, real refiner weights | 19.7 s per forward (stock 15.3) | n/a | peak 23.88 GiB allocated (stock 47.97) | vs stock: 2.73e-3 (eager) and 3.11e-3 (compiled); stock eager vs stock compiled: 2.93e-3; head grouping alone: bit-identical; repeat forwards: bit-identical | n/a | The difference comes from slicing the per-token work (bf16 rounding with row batching), and equals the stock path's own eager-vs-compiled difference. |
| 2026-11-26 | **`scripts/run_local_1gpu.sh --resolution 1080p`**, GPU 0 | launcher defaults (adds `MAGI2_PREVIEW_RELEASE_EXPERTS=1 MAGI2_REFINER_LOWMEM=1`), 100 preview + 5 refiner steps | 19.70 (preview); refiner 78.4 to 81.3 s per forward, about 159 s per step | **47 min 05 s** | **84.23 / -** (refiner stage: 54.82 GiB allocated, 57.73 reserved; decode 29.9 reserved) | n/a | `onegpu_1080p_100.mp4` | First 1080p clip on one card. Preview denoise 32 min 50 s, refiner about 13 min 15 s (two cards: 8 min 16 s). 57.0 GiB of preview experts released before the refiner. |
| 2026-11-26 | **`scripts/serve_local_1gpu.sh`** (`8ae9df2`), GPU 1: the service as a world of size 1 | 540p mode, one 3-step job through `scripts/magi2_client.py` | 20.3 | job 95.6 s; ready 17 s after start; clean stop 2 s | - / 86.55 | n/a | not kept | `serve.py` unchanged. 1080p through this service is untested. |
| 2026-11-26 | **native ComfyUI** (`comfyui-magi2-native/`, branch `feat/native-comfy`): the fork's pipeline inside ComfyUI 0.46.0's process (Python 3.14, torch 2.12.1, Triton 3.7.1; no Docker, MagiCompiler, flash_attn, diffusers or unfoldNd), isolated instance, `/prompt` API, GPU 1 | node defaults, 540p, 100 steps | about 21.8 | **36 min 21 s** (prompt 36 min 35 s) | - / 90.87 (torch peak 81.83 GiB allocated, 87.50 reserved) | text encoder embeddings bit-equal to the image's (transformers 5.15.1 vs 5.5.0, two prompts); diffusers stand-ins bit-equal to diffusers 0.38.0 on scheduler, image preprocessing and noise | `native_comfyui_540p_100.mp4` (as encoded by ComfyUI's Save Video) | Model load 11.1 s. torch reserves about 5 GiB more than in the image (87.5 vs 82.6). ComfyUI checkout not modified. |
| 2026-11-26 | native ComfyUI, **1080p**, GPU 0 | node defaults, 3 preview + 5 refiner steps | about 20.2 (preview) | 16 min 49 s (prompt) | 87.02 / - (torch peak 81.82 GiB allocated, 86.16 reserved) | rotary embedding fallback vs flash_attn's kernel: max abs diff 4.8e-7 in fp32, 3.1e-2 in bf16 | not kept (3 preview steps) | Refiner and its block-sparse flex attention ran in ComfyUI's Python. 1920x1088, 249 frames, 25 fps. |

## Per-step breakdown, real weights (task 2)

540p, seed 42, `prompts/fox_structured.json`, 5 steps, `MAGI2_PROFILE=1`, rank 0, median of
steps 3 to 5, measured step wall time 13.152 s. Rows are exclusive (nested regions are
subtracted). "Everything else" is zero by construction because the sampler wrappers cover
the whole loop body; the unattributed compute is the "compiled TransformerBlock" row.

| Category | Calls per step | ms | ms per call | % of step |
|---|---|---|---|---|
| Attention kernel (FA2) | 40 | 4742 | 118.6 | 36.1 |
| Ulysses all-to-all, q/k/v before attention | 40 | 1394 | 34.9 | 10.6 |
| Ulysses all-to-all, output after attention | 40 | 836 | 20.9 | 6.4 |
| `ep_dispatch` (all-to-all) | 36 | 397 | 11.0 | 3.0 |
| `ep_undispatch` (all-to-all) | 36 | 709 | 19.7 | 5.4 |
| Routing: `_route` (logits + top-k) | 36 | 325 | 9.0 | 2.5 |
| Routing: global sort | 36 | 41 | 1.1 | 0.3 |
| FP8 to bf16 conversion (`_expert_weight`) | 108 | 720 | 6.7 | 5.5 |
| MoE Triton kernel | 36 | 1772 | 49.2 | 13.5 |
| Compiled `TransformerBlock`, outside the custom ops | 1 | 1971 | | 15.0 |
| Custom-op glue, adapters, scheduler dispatch, sampler | | 211 | | 1.6 |
| Everything else | | 0.1 | | 0.0 |
| **Sum of rows** | | **13118** | | **99.7** |

Grouped: attention 36.1%; cross-GPU all-to-all 25.4% (Ulysses 17.0%, expert dispatch 8.4%);
MoE kernel plus FP8 conversion 19.0%; compiled block 15.0%; routing 2.8%.
The collective rows include time rank 0 spends waiting for rank 1 to reach the same
collective (`MAGI2_PROFILE_SKEW=1` separates the two; not run on real weights).
