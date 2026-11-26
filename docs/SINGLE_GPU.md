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

## Not tested

- 1080p through `serve_local_1gpu.sh`.
- Image-to-video on one card.
- Cards other than the RTX PRO 6000 Blackwell.
