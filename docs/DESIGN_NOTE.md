# Design note: where MAGI-2 on BigDog stands and the next speed-up

26 Nov 2026. Covers the decisions taken overnight, and the one large change that is
proposed but NOT started: a full NVFP4 model copy on each GPU, one guidance branch per GPU
(the brief's task 4, reshaped by the NVFP4 results). That change needs your go-ahead.

All numbers are from this host unless marked "estimate". Sources are the reports in this
directory and `wt-integ/docs/PERF_LOG.md`.

## 1. Decisions already taken, and why

| Decision | Reason | Evidence |
|---|---|---|
| ComfyUI calls a separate MAGI-2 service over HTTP; the model is not ported into ComfyUI | Every part of that route already ran on these cards. A native port needs a new MoE execution path, a different text encoder class, a Turbo VAE class and multi-GPU plumbing inside ComfyUI, none proven on sm_120 | `COMFY_NVFP4_FORMAT.md` sections B, D, G; `FORK_SCOUT_REPORT.md` B.6; `RUNTIME_PORT_REPORT.md` |
| NVFP4 is storage only; the expert maths stays bf16 | Triton has no FP4 operand for `tl.dot`; the cuBLASLt FP4 GEMM must also quantise activations (329 us per call against 8 us for the bf16 multiply at the tested size) and is one 2D matrix per call | `COMFY_NVFP4_FORMAT.md` B; `NVFP4_QUANT_REPORT.md` 6 |
| The checkpoint file uses ComfyUI's NVFP4 expert-bank layout | It costs nothing (the fork repacks at load, a pure reordering) and stock ComfyUI's loader accepts that layout, so a future native port can read the same file | `COMFY_NVFP4_FORMAT.md` A; `NVFP4_IMPL_REPORT.md` |
| The file uses MSE-optimal block scales | Same format, same size, lower error (8.2 % against 9.4 % weight error); it only costs time when writing the file | `NVFP4_QUANT_REPORT.md` 3 |
| Upstream PR #24 was used as an idea, not applied | It conflicts with the fork in three files and depends on PR #22's Blackwell-datacentre path | `FORK_SCOUT_REPORT.md` E.6 |

## 2. What NVFP4 bought on two GPUs (measured)

| | FP8 (before) | NVFP4 |
|---|---|---|
| s/step, 540p, 100 steps | 12.58 | 11.71 |
| Clip time, launcher | 24 min 58 s | 23 min 18 s |
| Peak memory per GPU (`nvidia-smi`) | 83.3 / 86.4 GiB | 60.6 / 64.2 GiB |
| Weight load | 60.5 s | 9.5 s from the pre-quantised file |
| MoE output error against bf16, real activations | 2.3 to 3.6 % | 7.2 to 12.6 % (6.2 to 10.9 % with the file's MSE scales) |
| Checkpoint on disk | 228 GB (bf16 source) | 71.8 GB |

The speed gain is small because the profile was never dominated by the experts:
attention 36 %, cross-GPU all-to-all 25 %, compiled block 15 %, MoE kernel 13.5 %,
FP8 conversion 5.5 % (the part NVFP4 mostly removed), routing 3 %.

The price is error: about 3.5 times the FP8 rounding error in the experts. Whether that
is visible is yours to judge from the clips (`clips/baseline_100.mp4` against
`clips/nvfp4_100.mp4` and `clips/nvfp4_ckpt_comfyui_100.mp4`, same seed and prompt).
As one number, not a verdict: frame PSNR between the NVFP4 clips and the FP8 baseline is
29.1 and 30.3 dB; the two NVFP4 clips differ from each other by 30.7 dB.

## 3. Proposal: full NVFP4 copy per GPU, one guidance branch each

Today both GPUs share one sequence holding the cond and uncond branches, split by context
parallelism (Ulysses all-to-all around every attention, 80 per step) and by expert
parallelism (each GPU holds 6 of 12 expert heads, 72 all-to-all per step). Together that
is 25 % of the step, about 3.3 s.

With NVFP4 a whole model is 66.9 GiB, so each GPU could hold all 12 expert heads and run
one branch alone. The only cross-GPU traffic left is one exchange of the two velocity
predictions per step.

| | Today (NVFP4, cp=2, ep=2) | Proposed (one branch per GPU) |
|---|---|---|
| Attention per GPU | 2 sequences x 57.9k tokens, 12 heads | 1 sequence x 57.9k tokens, 24 heads: same work |
| MoE per GPU | 115.7k tokens x 6 heads | 57.9k tokens x 12 heads: same work |
| All-to-all per step | 152 | 0 |
| s/step | 11.7 measured | about 8.5 to 9 (estimate: today minus the all-to-all share) |
| 100-step clip | 23 min | about 15 to 16 min (estimate) |
| Weights resident per GPU | 38.4 GiB | 66.9 GiB plus about 3.4 GiB of other resident data |
| Peak per GPU | 60.6 / 64.2 GiB measured | about 88 to 91 GiB (estimate) of 95.6 GiB |

Memory arithmetic for the estimate: 70.3 GiB resident, plus today's measured working set of
17.5 GiB (peak reserved minus allocated-after-load, the same in the FP8 and NVFP4 runs),
plus up to 3 GiB if a whole 12-head layer is dequantised to bf16 at once. GPU 1 also carries
3.3 to 3.6 GiB for the desktop session. So GPU 0 fits on paper; GPU 1 fits only if the
dequantisation is done in two 6-head halves. This is the main risk and it is unmeasured.

What has to be built:

1. Per-rank inputs: rank 0 gets the cond branch, rank 1 the uncond branch
   (`prepare_model_input()`, `_prepare_ref_image_cfg()`); the batch-of-2 assumptions sit
   outside the compiled block (`SOURCE_AUDIT.md` D), so the compiled graph itself should not
   need to change, but recompilation behaviour at the new shapes is unverified.
2. `cp_size = ep_size = 1` per rank while still launching two ranks, and one small exchange
   of the velocity predictions before `cfg_velocity()`.
3. The loader giving every rank all 3,072 experts (the pre-quantised file already holds
   them all; today each rank reads its half).
4. Dequantisation in two halves per layer to stay inside GPU 1.
5. Behind `MAGI2_CFG_PARALLEL=1`, default unchanged, with the usual checks: same seed
   against `nvfp4_100.mp4`, s/step, peak memory per GPU.

What could make it not worth it: it does not fit on GPU 1; the 1080p refiner stage cannot
share a card with a full preview copy (it would need the preview released first, as
today); or the remaining 75 % (attention above all) limits the gain to the estimate above
and no more.

Supporting facts from the single-process experiments. With synthetic weights and half the
experts, one process on one GPU ran the full 540p forward at 18.6 s/step, peaking at 87 to
91 GiB (`RUNTIME_PORT_REPORT.md`). With the real NVFP4 checkpoint (tested 26 Nov,
`tools/run_1gpu.sh`): 70.3 GiB allocated after load; compiled mode ran out of memory on the
second step; eager mode (`MAGI_COMPILE_COMPILE_MODE=NONE`) completed at 21.4 to 22.3 s/step
with a 93.2 GiB peak on a 95.0 GiB card. So "everything on one card, both branches" works
only in eager mode, with under 1 GiB to spare, and at about half the two-GPU speed. One
branch per card halves the tokens each card processes, which is why the proposal keeps both
cards busy instead; the same test suggests its working memory would be well below this
peak, but that is not measured.

**Recommendation:** worth doing, as the next step, if the NVFP4 clips look acceptable to
you. If they do not, the same change is not available with FP8 (a full FP8 copy is 120 GB),
and the fallback is the brief's original task 4 (Ulysses only, 17 %, expert dispatch stays).

## 4. Other levers, by size

| Lever | Expected effect | Status |
|---|---|---|
| Fewer steps | 50 steps: 14 min 1 s; 32 steps: 9 min 53 s (measured, FP8) | Clips `steps_50.mp4`, `steps_32.mp4` are ready for you to judge; default unchanged |
| Tile `64,256,64,1,8` for the MoE kernel | about 0.27 s/step (bench only) | Not tried in the model |
| Mixed precision experts | `W_up` is the least sensitive tensor (2.9 to 6.7 % output error when it alone is NVFP4, real activations). NVFP4 for `W_up` only, FP8 for `W_gate`/`W_down`, would sit between the two schemes: about 54 GiB per GPU after load (estimate) | Not built |
| Attention (36 % of the step) | Exact pre-norm/QKV lifetime release saves about 1.1 GiB of reservation in the short-run SSD profile | Implemented behind `MAGI2_PREVIEW_RELEASE_ATTENTION=1`; fused per-tile NVFP4 MoE decode is also available |
| Text-encode cache | Saves repeated encoding work; exact SSD layer streaming removes the 52 GB resident encoder | Implemented: `MAGI2_TEXT_FEATURE_CACHE_DIR` and `MAGI2_TEXT_ENCODER_SSD_STREAM=1`; bit-identical 8/1024-token and Docker/host comparisons |
| `OMP_NUM_THREADS=32` | No measurable difference from 16 | Measured, inconclusive |
