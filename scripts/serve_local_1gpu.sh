#!/usr/bin/env bash
# Resident MAGI-2 service on ONE 96 GB GPU: loads the model once, then serves jobs over
# HTTP (briefs/API_SPEC.md v1) on 127.0.0.1:8189, the same API as scripts/serve_local_2gpu.sh,
# so the comfyui-magi2-api node pack and scripts/magi2_client.py work unchanged.
# Same single-card settings as scripts/run_local_1gpu.sh (NVFP4 checkpoint required,
# cp=1 / ep=1, sequential guidance, eager blocks, VAEs parked in RAM while denoising).
# The service code is the 2-GPU one run as a torch.distributed world of size 1.
#
# Usage:
#   scripts/serve_local_1gpu.sh [--resolution 540p|1080p] [serve.py args...]
#   scripts/serve_local_1gpu.sh --stop        # stop a running service (from any shell)
# MAGI2_GPU selects the card (default 0). Service knobs (env) as in serve_local_2gpu.sh:
# MAGI2_SERVE_PORT, MAGI2_SERVE_NAME (default magi2-svc-serve-1gpu), MAGI2_SERVE_STOP_TIMEOUT,
# MAGI2_SERVE_KEEP. Job files live in $MAGI2_CACHE_HOST/serve while the service runs.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT="${MAGI2_CKPT_ROOT_HOST:-$(dirname "$REPO")/ckpt}"
CACHE="${MAGI2_CACHE_HOST:-$(dirname "$REPO")/cache-1gpu}"
GPU="${MAGI2_GPU:-0}"
IMAGE="${MAGI2_IMAGE:-sandai/magi-2-preview:latest}"
NAME="${MAGI2_SERVE_NAME:-magi2-svc-serve-1gpu}"
PORT="${MAGI2_SERVE_PORT:-8189}"
STOP_TIMEOUT="${MAGI2_SERVE_STOP_TIMEOUT:-60}"

# Ask the service to stop by itself (stop file: every rank exits 0, so torchrun
# exits 0 too); only if that does not work in time, signal the container.
request_stop() {
  docker exec "$NAME" touch /tmp/magi2_serve/stop >/dev/null 2>&1 || true
  timeout "$STOP_TIMEOUT" docker wait "$NAME" >/dev/null 2>&1 \
    || docker stop -t 10 "$NAME" >/dev/null 2>&1 || true
}

RESOLUTION=540p
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stop) request_stop; exit 0 ;;
    --resolution) RESOLUTION="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
case "$RESOLUTION" in
  1080p) CONFIG=configs/local/1gpu_refiner.json
         # Free preview experts while the refiner runs; re-stream per clip.
         : "${MAGI2_PREVIEW_RELEASE_EXPERTS:=1}"
         : "${MAGI2_REFINER_LOWMEM:=1}" ;;
  *)     CONFIG=configs/local/1gpu_preview.json ;;
esac

NVFP4_CKPT="${MAGI2_NVFP4_CKPT_HOST:-$(dirname "$REPO")/ckpt-nvfp4}"
if [[ ! -f "$NVFP4_CKPT/preview/nvfp4_manifest.json" ]]; then
  echo "[serve_local_1gpu] no pre-quantised NVFP4 checkpoint at $NVFP4_CKPT (preview/nvfp4_manifest.json missing)." >&2
  echo "[serve_local_1gpu] One card cannot hold the FP8 experts. Create it with scripts/quantize_nvfp4.py," >&2
  echo "[serve_local_1gpu] or point MAGI2_NVFP4_CKPT_HOST at an existing one." >&2
  exit 2
fi
NVFP4_MOUNT=(-v "$NVFP4_CKPT":/ckpt-nvfp4:ro -e MAGI2_NVFP4_CKPT=/ckpt-nvfp4)

mkdir -p "$CACHE/home" "$CACHE/magi_compiler" "$CACHE/magi_attention" "$CACHE/serve"
echo "[serve_local_1gpu] container $NAME, GPU $GPU, http://127.0.0.1:$PORT, mode $RESOLUTION" >&2

docker run --rm --name "$NAME" --gpus "\"device=$GPU\"" --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --user "$(id -u):$(id -g)" \
  -p "127.0.0.1:${PORT}:8189" \
  -v "$REPO":/workspace/magi2 -v "$CKPT":/ckpt:ro \
  -v "$CACHE/home":/tmp/home -v "$CACHE/magi_compiler":/tmp/magi_compiler_cache \
  -v "$CACHE/magi_attention":/tmp/magi_attention \
  -v "$CACHE/serve":/tmp/magi2_serve \
  -w /workspace/magi2 \
  -e HOME=/tmp/home -e MAGI2_CKPT_ROOT=/ckpt -e PYTHONPATH=/workspace/magi2 \
  -e PYTHONUNBUFFERED=1 \
  -e MAGI2_MOE_FP8="${MAGI2_MOE_FP8:-1}" \
  -e MAGI2_MOE_QUANT=nvfp4 \
  -e MAGI2_MOE_FUSED_NVFP4="${MAGI2_MOE_FUSED_NVFP4:-0}" \
  -e MAGI2_MOE_CPU_OFFLOAD="${MAGI2_MOE_CPU_OFFLOAD:-0}" \
  -e MAGI2_MOE_OFFLOAD_PIN="${MAGI2_MOE_OFFLOAD_PIN:-0}" \
  -e MAGI2_MOE_PREFETCH="${MAGI2_MOE_PREFETCH:-0}" \
  -e MAGI2_MOE_PREFETCH_LATE="${MAGI2_MOE_PREFETCH_LATE:-0}" \
  -e MAGI2_MOE_EMPTY_CACHE="${MAGI2_MOE_EMPTY_CACHE:-0}" \
  -e MAGI2_MOE_EXPERT_STORE="${MAGI2_MOE_EXPERT_STORE:-ram}" \
  -e MAGI2_MOE_SSD_COLD="${MAGI2_MOE_SSD_COLD:-0}" \
  -e MAGI2_MOE_SSD_LOOKAHEAD="${MAGI2_MOE_SSD_LOOKAHEAD:-1}" \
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
  -e MAGI2_NVFP4_BLOCK_SCALE="${MAGI2_NVFP4_BLOCK_SCALE:-}" "${NVFP4_MOUNT[@]}" \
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
  -e SKIP_LOAD_MODEL="${SKIP_LOAD_MODEL:-0}" \
  -e MAGI2_FAKE_TEXT_ENCODER="${MAGI2_FAKE_TEXT_ENCODER:-0}" \
  -e MAGI2_ATTN_BACKEND="${MAGI2_ATTN_BACKEND:-}" \
  -e MAGI2_REFINER_ATTN="${MAGI2_REFINER_ATTN:-}" \
  -e MAGI2_DUMP_ATTN_RANGES="${MAGI2_DUMP_ATTN_RANGES:-}" \
  -e MAGI2_VG="${MAGI2_VG:-}" -e MAGI2_AG="${MAGI2_AG:-}" \
  -e MAGI2_TURBO_VAE="${MAGI2_TURBO_VAE:-}" \
  -e MAGI2_TURBO_VAE_OUTPUT_OFFLOAD="${MAGI2_TURBO_VAE_OUTPUT_OFFLOAD:-0}" \
  -e MAGI2_TURBO_VAE_TILE_HW="${MAGI2_TURBO_VAE_TILE_HW:-}" \
  -e MAGI2_TURBO_VAE_TILE_OVERLAP="${MAGI2_TURBO_VAE_TILE_OVERLAP:-16}" \
  -e MAGI2_SAVE_LATENT_PATH="${MAGI2_SAVE_LATENT_PATH:-}" \
  -e MAGI2_PREVIEW_CACHE_DIR="${MAGI2_PREVIEW_CACHE_DIR:-}" \
  -e MAGI2_PREVIEW_CACHE_LOAD="${MAGI2_PREVIEW_CACHE_LOAD:-}" \
  -e MAGI2_SERVE_KEEP="${MAGI2_SERVE_KEEP:-20}" \
  -e MAGI2_SERVE_DESYNC_GRACE_S="${MAGI2_SERVE_DESYNC_GRACE_S:-120}" \
  -e MAGI2_SERVE_QUANT="${MAGI2_SERVE_QUANT:-nvfp4}" \
  -e MAGI2_SERVE_EXIT_TRACE="${MAGI2_SERVE_EXIT_TRACE:-}" \
  -e MAGI2_SERVE_FAULT_INJECTION="${MAGI2_SERVE_FAULT_INJECTION:-}" \
  -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}" \
  -e MAGI2_LOG_HOST_RSS="${MAGI2_LOG_HOST_RSS:-0}" \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e NCCL_ALGO='^NVLS' \
  -e NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}" \
  "$IMAGE" \
  torchrun --nnodes=1 --nproc_per_node=1 --rdzv-backend=c10d --rdzv-endpoint=localhost:29501 \
    inference/pipeline/serve.py --config "$CONFIG" --resolution "$RESOLUTION" \
    --host 0.0.0.0 --port 8189 "${ARGS[@]}" &
DOCKER_PID=$!

STOPPING=0
stop_service() {
  [[ "$STOPPING" == 1 ]] && return
  STOPPING=1
  echo "[serve_local_1gpu] stopping $NAME (up to ${STOP_TIMEOUT}s)" >&2
  request_stop
}
trap stop_service INT TERM

RC=0
while kill -0 "$DOCKER_PID" 2>/dev/null; do
  wait "$DOCKER_PID" && RC=0 || RC=$?
done
if [[ "$STOPPING" == 1 ]]; then
  echo "[serve_local_1gpu] stopped on request (container exit status $RC)" >&2
  exit 0
fi
echo "[serve_local_1gpu] service exited with status $RC" >&2
exit "$RC"
