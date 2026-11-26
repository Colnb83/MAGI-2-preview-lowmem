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
