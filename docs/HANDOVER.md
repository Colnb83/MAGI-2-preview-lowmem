# MAGI-2 on BigDog: handover, 26 Nov 2026

Everything is under `/home/colin/FASTSTORE/magi2/`. Nothing was pushed anywhere.

## What works now

1. **NVFP4 expert storage** in the fork, behind `MAGI2_MOE_QUANT=nvfp4` (unset = the old FP8
   behaviour). Storage is 4-bit; the expert maths stays bf16.
2. **A pre-quantised NVFP4 checkpoint**, `ckpt-nvfp4/preview/` (71.8 GB, 39 shards), written
   by `scripts/quantize_nvfp4.py`; the fork loads it directly when `MAGI2_MOE_QUANT=nvfp4`.
3. **A resident MAGI-2 service** (`scripts/serve_local_2gpu.sh`): loads the model once on
   both GPUs and serves jobs over HTTP on `127.0.0.1:8189` (submit, progress, cancel, result).
4. **A ComfyUI node pack**, `comfyui-magi2-api/`, that calls the service. It is installed in
   your ComfyUI as one symlink (see "What I changed outside this directory").
5. Proven end to end with real weights: ComfyUI `/prompt` -> node -> service -> a 100-step
   540p clip from the NVFP4 checkpoint, in 23 min 53 s.

6. **One GPU is enough now** (added later on 26 Nov). `scripts/run_local_1gpu.sh` runs
   540p and 1080p on a single 96 GB card, including GPU 1 beside the desktop;
   `scripts/serve_local_1gpu.sh` is the same HTTP service on one card. Requirements and
   the switches behind it: `wt-integ/docs/SINGLE_GPU.md`.
7. **MAGI-2 runs natively inside ComfyUI**: node pack `comfyui-magi2-native/` runs the
   fork's pipeline in ComfyUI's own process on one GPU, no Docker and no service. Proven
   through ComfyUI's `/prompt` API in an isolated instance at 540p (100 steps) and 1080p,
   and with two prompts in a row in one process (the second 540p clip skips the load and
   compile: 84 s against 144 s for 3 steps).

8. **MAGI-2 is a ComfyUI model type** (added 26 Nov, evening). With the `comfyui-magi2-native`
   pack loaded, the stock **Load Diffusion Model** node loads
   `magi2_preview_nvfp4_comfy.safetensors` and `magi2_refiner.safetensors` as normal `MODEL`s;
   stock SamplerCustomAdvanced, stock samplers and the stock Wan2.2 VAE run them, and ComfyUI
   loads and unloads them. Proven through `/prompt` at 540p (100 steps, 32 min 47 s) and
   1080p, two prompts in a row. The preview denoiser matches the pipeline to run-to-run noise;
   the refiner is bit-identical. Details and the graph: `comfyui-magi2-native/README.md`.

## Consumer engine MVP, 29 Nov 2026

`wt-integ` supports RAM-resident and lazy SSD expert stores, double-buffered prefetch, `scripts/plan_engine.py`, direct BF16 text-encoder tapping, refiner 32 GiB/layer streaming, and tiled TurboVAE decode. A full offline 100+5 1080p job produced a recognizable fox at 30.8 GiB preview / 23.72 GiB refiner reserved memory. Late buffer reuse caused noisy previews and is experimental; keep `MAGI2_MOE_PREFETCH_LATE=0`. Direct text tapping was ruled out by bit-identical embeddings, and tiled VAE reproduced the fox from the known-good latent. The native refiner-only probe passed at 30.69 GiB reserved after an allocator fix. Full HTTP 100+5 passed with a recognizable fox at 30.8 GiB preview / 19.42 GiB refiner reserved memory. Full native 100+5 also passed with a recognizable fox at 31.00 GiB allocated / 31.67 GiB reserved using synchronous experts, `MAGI2_MOE_EMPTY_CACHE=1` and `--disable-cuda-malloc`; its sampled device peak was 28.94 GiB. A further 22 GB profile passed full 100+5 native and HTTP runs with recognizable foxes; full native peaked at 21.35 GiB allocated / 21.69 GiB reserved. A separately validated CPU-residual five-step refiner reached 15.61 GiB allocated / 18.39 GiB reserved. These modes trade substantial speed for lower memory; see `SINGLE_GPU.md` for the switches and RAM limits. SSD cold mode reached 52.0 GiB host RSS.

The newer all-SSD path additionally streams the original Qwen text encoder and both models' non-expert layers without full CPU backups. Qwen features were bit-identical at 8 and 1024 tokens with 5.88 GiB peak RSS; persistent prompt-feature caching is implemented. An all-SSD two-step 540p job completed with valid media at 9.3 GiB RSS after decode and 11.8 GiB reserved after denoise. The refiner's direct-CPU activation path matched the RAM layer store in the small A/B probe; full-size alternating forwards peaked at 8.74 GiB. Fused per-tile NVFP4 decode, single-layer lookahead, exact attention-allocation release and CPU-parked pre/post adapters and a BF16 pre-adapter output reached 16.04 GiB physical GPU memory and 10.1 GiB peak RSS in a clean one-step preview. A complete 1+1 1080p job also passed. The full 100-preview + 5-refiner-step 1080p schedule now passes the 18 GiB VRAM / 32 GiB RAM target with a recognizable fox: **17.0049 GiB physical GPU memory** (17413 MiB over 1756 five-second samples), **28.9 GiB peak process RSS**, and **8732.4 s (145.5 min)** total runtime. The output is `wt-integ/output/runs/consumer_18gb_final_1080_full/sample_000.mp4`. This is about 3x the full 32 GiB HTTP job's runtime, with substantial SSD traffic and latency as the trade-off. See `wt-integ/docs/SINGLE_GPU.md` and `docs/PERF_LOG.md` for the complete profile and measurements.

## Use it (fish)

### One GPU

```fish
cd /home/colin/FASTSTORE/magi2/wt-integ
env MAGI2_GPU=1 scripts/run_local_1gpu.sh --resolution 540p --seed 42 --prompt-file prompts/fox_structured.json
env MAGI2_GPU=0 scripts/run_local_1gpu.sh --resolution 1080p --seed 42 --prompt-file prompts/fox_structured.json
env MAGI2_GPU=1 scripts/serve_local_1gpu.sh --resolution 540p
```

100 steps take 37 min at 540p (22 s/step) and 47 min at 1080p; two cards take 23 and 37.

Native ComfyUI: the pack is linked into your ComfyUI (one symlink under `custom_nodes/`).
Start ComfyUI with the weights' locations and the model-paths file (it lives outside your
checkout and only tells ComfyUI where the MAGI-2 files already are):

```fish
cd /home/colin/SAMSUNGSSD/comfyui
env MAGI2_CKPT_ROOT=/home/colin/FASTSTORE/magi2/ckpt MAGI2_NVFP4_CKPT=/home/colin/FASTSTORE/magi2/ckpt-nvfp4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/colin/anaconda3/bin/python main.py --disable-cuda-malloc --extra-model-paths-config /home/colin/FASTSTORE/magi2/comfy-models/extra_model_paths.yaml
```

Two ways to use it, both in `comfyui-magi2-native/workflows/` (API format):

- **Model workflow** (`magi2_model_api.json`, `magi2_model_1080p_api.json`): stock Load
  Diffusion Model + SamplerCustomAdvanced + VAE Decode, with the MAGI-2 nodes for the empty
  latent, text encode, guider (video/audio CFG and `cfg_rescale`), sigmas, sampler and audio
  decode.
- **Pipeline node** (`magi2_native_api.json`): Load (native, 1 GPU) -> Generate (native) ->
  Create Video -> Save Video.

Pick the card with ComfyUI's own `--cuda-device 0` (or 1). The loader node's two path
inputs can stay empty when those variables are set. It uses about 82 to 88 GiB of the
card while loaded; run **MAGI-2 Unload (native)** before other large models.

### Two GPUs (service)


Start the service (foreground; Ctrl-C stops it cleanly):

```fish
cd /home/colin/FASTSTORE/magi2/wt-integ
env MAGI2_MOE_QUANT=nvfp4 scripts/serve_local_2gpu.sh --resolution 540p
```

It is ready about 15 s after start with the NVFP4 checkpoint (about 60 s with the old FP8
path: leave `MAGI2_MOE_QUANT` out). Check it, or stop it from another terminal:

```fish
curl -sS http://127.0.0.1:8189/health
/home/colin/FASTSTORE/magi2/wt-integ/scripts/serve_local_2gpu.sh --stop
```

In ComfyUI (restart it once so it picks up the node pack), category **MAGI-2**:

- **MAGI-2 Generate (service)**: prompt (plain text, or the structured-caption JSON pasted
  in), seed, steps, resolution, optional first-frame image. Outputs frames, audio, fps and
  the path of the service's original mp4 (saved under ComfyUI's `output/MAGI-2/`).
- Wire `frames`, `fps` and `audio` into core **Create Video** and then **Save Video**.
- **MAGI-2 Service Status** shows the `/health` answer.
- Guidance inputs at `-1` mean "service default" (5.0 video, 7.0 audio).

A ready-made workflow in API format: `comfyui-magi2-api/workflows/magi2_service_api.json`.
There is no drag-and-drop (UI format) workflow file; the graph is those four nodes.

Without ComfyUI, the same service from the shell:

```fish
cd /home/colin/FASTSTORE/magi2/wt-integ
/home/colin/anaconda3/bin/python scripts/magi2_client.py run --prompt-file prompts/fox_structured.json --steps 50 -o fox.mp4
```

One-shot run without the service, as before, now with NVFP4:

```fish
cd /home/colin/FASTSTORE/magi2/wt-integ
env MAGI2_MOE_QUANT=nvfp4 scripts/run_local_2gpu.sh --resolution 540p --seed 42 --prompt-file prompts/fox_structured.json
```

## Numbers (540p, seed 42, `prompts/fox_structured.json`, this host)

| Run | s/step | Clip time | Peak GiB (GPU0 / GPU1) |
|---|---|---|---|
| Baseline, FP8, 100 steps | 12.58 | 24 min 58 s | 83.3 / 86.4 |
| FP8, 50 steps | 12.42 | 14 min 1 s | 83.3 / 86.8 |
| FP8, 32 steps | 12.41 | 9 min 53 s | 83.3 / 86.4 |
| NVFP4 (quantised at load), 100 steps | 11.71 | 23 min 18 s | 60.6 / 64.2 |
| NVFP4 checkpoint, from ComfyUI through the service, 100 steps | about 11.7 | 23 min 53 s (ComfyUI prompt) | 60.6 / 63.6 |

- The README's 17.4 s/step does not apply here: this machine does 12.6.
- NVFP4 saves about 22.5 GiB per GPU and 0.9 s per step; the 11.71 against 12.58 comes
  from two separate runs, not a controlled A/B.
- Weight load: 60.5 s (FP8), 9.5 s (NVFP4 checkpoint).
- The first job of every service process pays compilation again: first step 60 to 135 s,
  first decode 45 to 156 s. Later jobs do not.
- Full table and the per-step profile: `wt-integ/docs/PERF_LOG.md`.

## Clips for you to judge (`clips/`)

| File | What |
|---|---|
| `baseline_100.mp4` | FP8, 100 steps: the reference |
| `nvfp4_100.mp4` | NVFP4 quantised at load, 100 steps |
| `nvfp4_ckpt_comfyui_100.mp4` | NVFP4 checkpoint, generated from ComfyUI through the service |
| `nvfp4_ckpt_comfyui_100_comfy_saved.mp4` | the same clip as re-encoded by ComfyUI's Save Video |
| `steps_50.mp4`, `steps_32.mp4` | FP8 at 50 and 32 steps |
| `onegpu_540p_100.mp4`, `onegpu_1080p_100.mp4` | one GPU, `run_local_1gpu.sh`, fox prompt, 100 steps |
| `native_comfyui_540p_100.mp4` | native ComfyUI node pack, fox prompt, 100 steps (as encoded by Save Video) |
| `coffee_nvfp4.mp4`, `coffee_nvfp4_lowcfg.mp4`, `coffee_fp8.mp4` | the coffee-shop prompt: NVFP4 default guidance, NVFP4 with guidance 3.0 / 4.5, FP8. For the saturation and audio-artifact question |
| `orangutan_rollercoaster.mp4`, `orangutan_rollercoaster_1080p.mp4` | your sample prompt at 540p and 1080p, NVFP4 checkpoint, two GPUs |

I did not judge visual quality. Measured facts only: every clip is 896x512, 12.5 fps,
10 s, with audio between -40.7 and -43.5 dB mean (not silent). The NVFP4 experts carry about
3.5 times the FP8 rounding error (MoE output error on real activations: 7.2 to 12.6 % for
NVFP4 at load, 6.2 to 10.9 % for the checkpoint, 2.3 to 3.6 % for FP8). Frame PSNR between
the NVFP4 clips and the baseline is 29.1 and 30.3 dB. Clips are not bit-reproducible on this
setup even with `--deterministic` (two identical 3-step runs differ by 40.3 dB), so small
differences between any two runs are expected.

## What did not work, or was found wrong

- **Superseded, see item 6 above: one card now has 8 GiB or more spare.** The first test
  was: a single 96 GB card holds the model only just, and slowly. Tested on 26 Nov with the
  real NVFP4 checkpoint in one process on GPU 0 at 540p (branch `exp/1gpu-nvfp4`, worktree
  `wt-1gpu`, `tools/run_1gpu.sh`): with the compiler on it ran out of memory on the second
  step; with `MAGI_COMPILE_COMPILE_MODE=NONE` (eager) it completed, at 21.4 to 22.3 s/step
  against 11.7 on two cards, peaking at 93.2 GiB allocated of a 95.0 GiB card. That leaves
  under 1 GiB, so it would not fit on GPU 1, which carries the desktop. My earlier statement
  here that one card "cannot hold the model" was a projection and was wrong for eager mode.
- **The brief had several wrong facts** (experts per GPU 1,536 not 768, about 115k tokens not
  30k, and others): `notes/SOURCE_AUDIT.md`.
- **MAGI-2 is not a ComfyUI model type.** Both node packs run the fork's own pipeline (the
  service pack in Docker, the native pack inside ComfyUI's process), so ComfyUI's samplers,
  schedulers, LoRA nodes and memory management do not act on it.
- **`OMP_NUM_THREADS=32` against 16:** no measurable difference; text encoding varied from 12
  to 42 s between runs regardless.
- An independent review (`notes/REVIEW_INTEGRATION.md`) found one serious bug, in the 1080p
  reload path, and one memory leak on a failed result write; both are fixed on `integration`.
  Three lesser findings are open: see "Unverified and open".

## Unverified and open

- **CPU-resident expert prep, 28 Nov 2026 (uncommitted in `wt-integ`):** `MAGI2_MOE_CPU_OFFLOAD=1` keeps routed NVFP4 codes/scales in RAM and stages them synchronously for the existing GPU dequant kernel; `MAGI2_MOE_OFFLOAD_PIN=1` optionally pins the whole store. Defaults remain resident. CPU synthetic load/layout/release/reload passed for all three matrices, and real layer-19 `W_down` repacked byte-exactly. A real-weights four-step 540p GPU 1 run completed with valid video/audio: 10.5 GB allocated / 15.0 GB reserved after init and 10.6 / 27.0 after denoise, against resident init 67.5 / 72.0. Steps 3-4 were 34.03 / 32.50 s with route dumping. Double-buffered next-layer prefetch (`MAGI2_MOE_PREFETCH=1`) is now implemented: focused probes were bit-exact in pinned/unpinned modes with at most two staged layers, and five-step real-weights runs completed with 350 hits / 10 first-layer misses. Unpinned and pinned prefetch were effectively tied; unpinned used 109.0 GB host RSS against 118.8 GB pinned. The 100-step 540p run completed with valid media: 46 min 28 s total, 26.91 s/step median for steps 3-100, 12.2 GB allocated / 30.8 GB reserved after denoise, and 7000 hits / 200 expected misses. The two-clip 1080p release/reload validation also completed: both outputs are valid 1920x1088 video with stereo audio; each released 57.0 GiB for the refiner, and clip 2 reloaded experts in 16.2 s before generating successfully. Service validation has passed repeated 540p jobs and a 1080p job; native ComfyUI results are in `docs/PERF_LOG.md`. Details: `wt-integ/docs/SINGLE_GPU.md`, `docs/PERF_LOG.md`.
- **Route-cache prep:** multi-call routes-only dumps and `scripts/nvfp4_probe.py routes` now analyze every earlier/later call pair. Single-GPU sequential-CFG dumps show early layers using 91-96% of all 3,072 experts and late layers 60-82%; hot-set stability varies sharply by layer and CFG call pair. Route coverage is not equivalent to bytes saved. Data: `wt-integ/output/route_overlap_v4.json`; prior two-rank analysis: `scratch-nvfp4-quant/route_offload_analysis.json`.

- **1080p works on two cards through the launcher, not yet through the service.** Run on
  26 Nov with NVFP4: `--resolution 1080p`, 36 min 35 s, peak 89.1 / 94.6 GiB (GPU 1 within
  1 GiB of full during the refiner), clip `clips/orangutan_rollercoaster_1080p.mp4`. Through
  the service, no 1080p job has completed (the first 1080p decode did not finish inside a
  9-minute test without weights; the real decode took 6 minutes). Treat 1080p in the service
  as untested.
- **1080p on a single card now works** with the memory-bounded refiner forward
  (`MAGI2_REFINER_LOWMEM=1`, on by default in the 1-GPU launchers): 47 min 5 s, clip
  `clips/onegpu_1080p_100.mp4`. Not tested through `serve_local_1gpu.sh`.
- **Native ComfyUI pack:** tested only over the HTTP API in an isolated instance, not in
  your real ComfyUI with your other custom nodes loaded, and not in a browser. Image input
  is untested, and image-to-video is not implemented in the model workflow (the pipeline
  node has it). Since then: image-to-video was added to the model workflow and checked
  against the pipeline, and the pack (self-contained: the fork's inference code is vendored)
  was pushed on 26 Nov to the PRIVATE repository
  `https://github.com/Colnb83/comfyui-magi2-native` (branch `master`) at your request. The
  fork itself (`wt-integ`) has not been pushed anywhere. The UI-format workflow files were
  generated, not opened in a browser.
- **`cfg_rescale` 0.7:** in your viewing of the coffee-shop clips it gave more realistic
  background motion, and in one clip the subject stopped lip-syncing; not established whether
  that is the setting or the seed. Default stays 0. Clips: `clips/coffee_seed4[34]_*.mp4`.
- **Saturation** is closed: it was the style of the earlier prompts, not a fault.
- **Adapter (LoRA) training** works on one card and a 6,000-step run on the Wednesday data
  was started on 27 Nov; whether it learns the character or voice is not known yet. State,
  measurements and the resume command: `notes/TRAINING_STATUS.md`. The stock ComfyUI LoRA
  loader works on the MAGI-2 model (non-expert weights only).
- **`friend-kit/`** is a standalone script that rebuilds the two ComfyUI model files from the
  original release and uploads them to `colinb83/MAGI-2-preview-NVFP4`. Tested locally with
  upload disabled (6 min 19 s, 1.42 GiB of GPU memory). It contains a write key in plain
  text: revoke the key once the upload is done. torch reserves about 5 GiB more natively than in the Docker image (87.5
  against 82.6 GiB), leaving about 4.7 GiB spare on GPU 1 beside the desktop.
- **The clips from one card are not compared with the two-card ones for quality**; that is
  for you (`clips/onegpu_540p_100.mp4` against `clips/nvfp4_100.mp4`, same prompt and seed).
- **The ComfyUI progress bar and Cancel in a browser.** Both were exercised over ComfyUI's
  HTTP API (cancel against a mock, progress against the real service), not looked at in the
  UI.
- **ComfyUI and the service share the GPUs** and ComfyUI cannot see the service's memory
  (with NVFP4: about 47 GiB per card after loading, 50 to 54 GiB held between jobs, up to
  64 GiB while generating). Loading other large
  models in ComfyUI while a job runs could run a card out of memory.
- **Open review findings:** a job that fails on rank 1 during decode can take the service
  down if rank 0's decode then runs longer than 120 s; `scripts/quantize_nvfp4.py` resumes
  into an existing output directory by file name only (do not point it at `ckpt-nvfp4/` with
  a different source), and writes its manifest non-atomically; the service has no limit on
  queue length or request concurrency.
- **Image-to-video from ComfyUI** with real weights: the service did it from the shell
  client; the node's image input was only tested against the mock.
- Step time drifted from 12.1 to 12.8 s during the FP8 baseline; cause not found.

## Not started: the larger speed-up

`notes/DESIGN_NOTE.md` proposes a full NVFP4 copy on each GPU with one guidance branch per
GPU, which removes all cross-GPU traffic (25 % of the step): an estimated 8.5 to 9 s/step,
about 15 to 16 minutes per 100-step clip. It is marginal on memory (about 88 to 91 of
95.6 GiB, estimated) and I have not built it. It needs your go-ahead, and it only makes
sense if the NVFP4 clips look acceptable to you.

## What I changed outside this directory

- **`comfy-models/`** (new): `diffusion_models/magi2_preview_nvfp4_comfy.safetensors` (66.9 GiB),
  `diffusion_models/magi2_refiner.safetensors` (12.6 GiB), `other/` (an earlier 67 GiB merge in
  the bank layout that nothing uses; safe to delete), and `extra_model_paths.yaml`.
- **ComfyUI:** two symlinks under `/home/colin/SAMSUNGSSD/comfyui/custom_nodes/`:
  `comfyui-magi2-api` and `comfyui-magi2-native`, each to the directory of that name in
  `/home/colin/FASTSTORE/magi2/` (remove the second the same way as the first, below). Nothing else in that checkout, its
  models or your conda environments was written. Remove it with:
  ```fish
  rm /home/colin/SAMSUNGSSD/comfyui/custom_nodes/comfyui-magi2-api
  ```
- **Docker:** pulled `sandai/magi-2-preview:latest` (41.5 GB, the digest the fork was tested
  on).
- **FASTSTORE:** deleted the four `kimi-k31u-mxfp4-q8_0-*.gguf` shards at your request.
- **Weights:** `ckpt/` (286 GB) is set read-only (`chmod -R a-w`) as a safeguard while agents
  were running. Undo, for example before re-running the downloader:
  ```fish
  chmod -R u+w /home/colin/FASTSTORE/magi2/ckpt
  ```

## Where things are

| Path | What |
|---|---|
| `wt-integ/` (branch `integration`) | **Use this.** Everything merged: profiler, bench, service, NVFP4, PERF_LOG |
| `MAGI-2-preview-2gpu/` | the original clone; `main` is untouched at `a57d152`, checked out on `perf/log` |
| `wt-profile`, `wt-bench`, `wt-service`, `wt-nvfp4`, `wt-runtime`, `wt-nvfp4-run` | the per-feature worktrees the agents used; safe to remove with `git worktree remove` |
| `ckpt-nvfp4/` | the NVFP4 checkpoint (67 GiB) |
| `comfyui-magi2-api/` | the service node pack (its own git repository) |
| `comfyui-magi2-native/` | the native node pack (its own git repository); `magi2_fork` in it is a symlink to `wt-integ` |
| `wt-1gpu-preview`, `wt-1gpu-refiner`, `wt-native`, `wt-1gpu` | worktrees of the single-GPU and native work, all merged into `integration` |
| `notes/` | reports: design note, source audit, NVFP4 measurements, service, node pack, review |
| `clips/`, `logs/` | clips above; raw logs of every timed run |
| `cache*/`, `scratch-*/`, `ext/` | compile caches (about 20 GB), agents' scratch (about 13 GB), cloned prior art. Safe to delete once you no longer need the logs |
| `tools/` | the timing wrapper, approval relay and end-to-end test I used |

All commits are local and carry the placeholder author `colin <colin@BigDog.local>`;
rewrite it before publishing. The agents were Claude Code (profiler, bench, service, NVFP4,
research) and Kimi Code (source audit, node pack, independent review). DeepSeek was not
used: the only model route this session exposed for DeepSeek Harness subagents was
Anthropic, so the independent review went to Kimi instead.
