#!/usr/bin/env bash
# Run MAGI-2-preview on ONE 96 GB GPU (RTX PRO 6000 Blackwell class) inside the
# official sandai/magi-2-preview image. Single process, no torch.distributed:
#   - NVFP4 expert storage from the pre-quantised checkpoint (required: the FP8
#     experts are 108.7 GB and do not fit on one card)
#   - cp=1 / ep=1 configs under configs/local/
#   - one guidance branch per forward (MAGI2_CFG_SEQUENTIAL=1), eager blocks
#     (MAGI_COMPILE_COMPILE_MODE=NONE), VAEs parked in host RAM while denoising
#     (MAGI2_VAE_OFFLOAD_MODE=roundtrip): together these keep the peak well under the card
#   - 1080p: preview experts released before the refiner, memory-chunked refiner
#     forward (MAGI2_REFINER_LOWMEM=1)
#
# Usage:
#   scripts/run_local_1gpu.sh [--resolution 540p|1080p] [entry.py args...]
# MAGI2_GPU selects the card (default 0). Output goes to output/runs/<timestamp>/
# unless --output <repo-relative dir> is given.
# Every default below can be overridden from the environment; the quality knobs of
# scripts/run_local_2gpu.sh (MAGI2_VG / MAGI2_AG, MAGI2_TURBO_VAE, MAGI2_PREVIEW_CACHE_*)
# work the same way.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT="${MAGI2_CKPT_ROOT_HOST:-$(dirname "$REPO")/ckpt}"
CACHE="${MAGI2_CACHE_HOST:-$(dirname "$REPO")/cache-1gpu}"
IMAGE="${MAGI2_IMAGE:-sandai/magi-2-preview:latest}"
NVFP4_CKPT="${MAGI2_NVFP4_CKPT_HOST:-$(dirname "$REPO")/ckpt-nvfp4}"
GPU="${MAGI2_GPU:-0}"

if [[ ! -f "$NVFP4_CKPT/preview/nvfp4_manifest.json" ]]; then
  echo "[run_local_1gpu] no pre-quantised NVFP4 checkpoint at $NVFP4_CKPT (preview/nvfp4_manifest.json missing)." >&2
  echo "[run_local_1gpu] One card cannot hold the FP8 experts. Create it with scripts/quantize_nvfp4.py," >&2
  echo "[run_local_1gpu] or point MAGI2_NVFP4_CKPT_HOST at an existing one." >&2
  exit 2
fi
mkdir -p "$CACHE/home" "$CACHE/magi_compiler" "$CACHE/magi_attention" "$REPO/output"

RESOLUTION=540p
OUTPUT="output/runs/$(date +%Y%m%d_%H%M%S)"
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --resolution) RESOLUTION="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
case "$RESOLUTION" in
  1080p) CONFIG=configs/local/1gpu_refiner.json
         : "${MAGI2_PREVIEW_RELEASE_EXPERTS:=1}"
         : "${MAGI2_REFINER_LOWMEM:=1}" ;;
  *)     CONFIG=configs/local/1gpu_preview.json ;;
esac
[[ " ${ARGS[*]-} " == *" --prompt"* || " ${ARGS[*]-} " == *" --samples"* ]] \
  || ARGS+=(--prompt "A red fox trots through fresh snow at dawn, breath steaming, soft crunching footsteps.")

mkdir -p "$REPO/$OUTPUT"
echo "[run_local_1gpu] GPU $GPU, $RESOLUTION, NVFP4 checkpoint $NVFP4_CKPT" >&2
echo "[run_local_1gpu] output -> $REPO/$OUTPUT" >&2
exec docker run --rm --gpus "\"device=$GPU\"" --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --user "$(id -u):$(id -g)" \
  -v "$REPO":/workspace/magi2 -v "$CKPT":/ckpt:ro -v "$NVFP4_CKPT":/ckpt-nvfp4:ro \
  -v "$CACHE/home":/tmp/home -v "$CACHE/magi_compiler":/tmp/magi_compiler_cache \
  -v "$CACHE/magi_attention":/tmp/magi_attention \
  -w /workspace/magi2 \
  -e HOME=/tmp/home -e MAGI2_CKPT_ROOT=/ckpt -e PYTHONPATH=/workspace/magi2 \
  -e MAGI2_NO_DIST=1 \
  -e MAGI2_MOE_FP8=1 -e MAGI2_MOE_QUANT=nvfp4 -e MAGI2_NVFP4_CKPT=/ckpt-nvfp4 \
  -e MAGI2_MOE_FUSED_NVFP4="${MAGI2_MOE_FUSED_NVFP4:-0}" \
  -e MAGI2_MOE_CPU_OFFLOAD="${MAGI2_MOE_CPU_OFFLOAD:-0}" \
  -e MAGI2_MOE_OFFLOAD_PIN="${MAGI2_MOE_OFFLOAD_PIN:-0}" \
  -e MAGI2_MOE_PREFETCH="${MAGI2_MOE_PREFETCH:-0}" \
  -e MAGI2_MOE_PREFETCH_LATE="${MAGI2_MOE_PREFETCH_LATE:-0}" \
  -e MAGI2_MOE_EMPTY_CACHE="${MAGI2_MOE_EMPTY_CACHE:-0}" \
  -e MAGI2_MOE_EXPERT_STORE="${MAGI2_MOE_EXPERT_STORE:-ram}" \
  -e MAGI2_MOE_SSD_COLD="${MAGI2_MOE_SSD_COLD:-0}" \
  -e MAGI2_MOE_SSD_LOOKAHEAD="${MAGI2_MOE_SSD_LOOKAHEAD:-1}" \
  -e MAGI2_MOE_DUMP_DIR="${MAGI2_MOE_DUMP_DIR:-}" -e MAGI2_MOE_DUMP_CALL="${MAGI2_MOE_DUMP_CALL:-1}" \
  -e MAGI2_MOE_DUMP_CALLS="${MAGI2_MOE_DUMP_CALLS:-}" \
  -e MAGI2_MOE_DUMP_KEYS="${MAGI2_MOE_DUMP_KEYS:-0,1,8,17,26,34,35}" \
  -e MAGI2_MOE_DUMP_ROUTES_ONLY="${MAGI2_MOE_DUMP_ROUTES_ONLY:-0}" \
  -e MAGI_COMPILE_COMPILE_MODE="${MAGI_COMPILE_COMPILE_MODE:-NONE}" \
  -e MAGI2_CFG_SEQUENTIAL="${MAGI2_CFG_SEQUENTIAL:-1}" \
  -e MAGI2_ADAPTER="${MAGI2_ADAPTER:-}" \
  -e MAGI2_REFINER_LOWMEM="${MAGI2_REFINER_LOWMEM:-0}" \
  -e MAGI2_REFINER_32GB="${MAGI2_REFINER_32GB:-0}" \
  -e MAGI2_REFINER_STREAM_LAYERS="${MAGI2_REFINER_STREAM_LAYERS:-0}" \
  -e MAGI2_REFINER_NONEXPERT_STORE="${MAGI2_REFINER_NONEXPERT_STORE:-ram}" \
  -e MAGI2_REFINER_CPU_ACTIVATIONS="${MAGI2_REFINER_CPU_ACTIVATIONS:-0}" \
  -e MAGI2_REFINER_LOWMEM_LOG="${MAGI2_REFINER_LOWMEM_LOG:-}" \
  -e MAGI2_REFINER_LOWMEM_TOKENS="${MAGI2_REFINER_LOWMEM_TOKENS:-}" -e MAGI2_REFINER_LOWMEM_HEADS="${MAGI2_REFINER_LOWMEM_HEADS:-}" \
  -e MAGI2_PREVIEW_OFFLOAD_MODE="${MAGI2_PREVIEW_OFFLOAD_MODE:-gpu}" \
  -e MAGI2_PREVIEW_STREAM_LAYERS="${MAGI2_PREVIEW_STREAM_LAYERS:-0}" \
  -e MAGI2_PREVIEW_NONEXPERT_STORE="${MAGI2_PREVIEW_NONEXPERT_STORE:-ram}" \
  -e MAGI2_PREVIEW_MEMORY_LOG="${MAGI2_PREVIEW_MEMORY_LOG:-0}" \
  -e MAGI2_PREVIEW_RELEASE_RESIDUAL="${MAGI2_PREVIEW_RELEASE_RESIDUAL:-0}" \
  -e MAGI2_PREVIEW_RELEASE_ATTENTION="${MAGI2_PREVIEW_RELEASE_ATTENTION:-0}" \
  -e MAGI2_PREVIEW_CPU_ADAPTERS="${MAGI2_PREVIEW_CPU_ADAPTERS:-0}" \
  -e MAGI2_PREVIEW_RELEASE_INPUT="${MAGI2_PREVIEW_RELEASE_INPUT:-0}" \
  -e MAGI2_PREVIEW_PREADAPTER_BF16="${MAGI2_PREVIEW_PREADAPTER_BF16:-0}" \
  -e MAGI2_TEXT_ENC_OFFLOAD_MODE="${MAGI2_TEXT_ENC_OFFLOAD_MODE:-cpu}" \
  -e MAGI2_TEXT_ENCODER_DIRECT_TAP="${MAGI2_TEXT_ENCODER_DIRECT_TAP:-0}" \
  -e MAGI2_TEXT_ENCODER_SSD_STREAM="${MAGI2_TEXT_ENCODER_SSD_STREAM:-0}" \
  -e MAGI2_TEXT_FEATURE_CACHE_DIR="${MAGI2_TEXT_FEATURE_CACHE_DIR:-}" \
  -e MAGI2_REFINER_OFFLOAD_MODE="${MAGI2_REFINER_OFFLOAD_MODE:-roundtrip}" \
  -e MAGI2_VAE_OFFLOAD_MODE="${MAGI2_VAE_OFFLOAD_MODE:-roundtrip}" \
  -e MAGI2_PREVIEW_RELEASE_EXPERTS="${MAGI2_PREVIEW_RELEASE_EXPERTS:-0}" \
  -e MAGI2_ATTN_BACKEND="${MAGI2_ATTN_BACKEND:-}" \
  -e MAGI2_REFINER_ATTN="${MAGI2_REFINER_ATTN:-}" \
  -e MAGI2_VG="${MAGI2_VG:-}" -e MAGI2_AG="${MAGI2_AG:-}" \
  -e MAGI2_TURBO_VAE="${MAGI2_TURBO_VAE:-}" \
  -e MAGI2_TURBO_VAE_OUTPUT_OFFLOAD="${MAGI2_TURBO_VAE_OUTPUT_OFFLOAD:-0}" \
  -e MAGI2_TURBO_VAE_TILE_HW="${MAGI2_TURBO_VAE_TILE_HW:-}" \
  -e MAGI2_TURBO_VAE_TILE_OVERLAP="${MAGI2_TURBO_VAE_TILE_OVERLAP:-16}" \
  -e MAGI2_SAVE_LATENT_PATH="${MAGI2_SAVE_LATENT_PATH:-}" \
  -e MAGI2_PREVIEW_CACHE_DIR="${MAGI2_PREVIEW_CACHE_DIR:-}" \
  -e MAGI2_PREVIEW_CACHE_LOAD="${MAGI2_PREVIEW_CACHE_LOAD:-}" \
  -e MAGI2_PROFILE="${MAGI2_PROFILE:-}" \
  -e MAGI2_LOG_HOST_RSS="${MAGI2_LOG_HOST_RSS:-0}" \
  -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}" \
  -e PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  "$IMAGE" \
  python inference/pipeline/entry.py --config "$CONFIG" --resolution "$RESOLUTION" \
    --seconds 10 --output "$OUTPUT" "${ARGS[@]}"
