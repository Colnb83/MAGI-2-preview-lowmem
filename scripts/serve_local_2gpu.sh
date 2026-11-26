#!/usr/bin/env bash
# Resident MAGI-2 service on 2x RTX PRO 6000 Blackwell: loads the model once on both
# GPUs, then serves jobs over HTTP (briefs/API_SPEC.md v1) on 127.0.0.1:8189.
# Same Docker image, mounts and env knobs as scripts/run_local_2gpu.sh.
#
# Usage:
#   scripts/serve_local_2gpu.sh [--resolution 540p|1080p] [serve.py args...]
#   scripts/serve_local_2gpu.sh --stop        # stop a running service (from any shell)
# Runs in the foreground; Ctrl-C or SIGTERM stops it cleanly (a running job is
# cancelled at its next denoising step first).
# Service knobs (env): MAGI2_SERVE_PORT (host port, default 8189), MAGI2_SERVE_NAME
# (container name, default magi2-svc-serve), MAGI2_SERVE_STOP_TIMEOUT (seconds
# allowed for a clean stop before the container is signalled, default 60), MAGI2_SERVE_KEEP (finished jobs kept,
# default 20), MAGI2_SERVE_DESYNC_GRACE_S (default 120), MAGI2_SERVE_QUANT (label
# reported by /health; default nvfp4 when MAGI2_MOE_QUANT=nvfp4, else fp8 when
# MAGI2_MOE_FP8=1, else bf16). MAGI2_MOE_QUANT=nvfp4 selects NVFP4 expert storage,
# loaded from ../ckpt-nvfp4 when that checkpoint exists.
# Job files (mp4, raw frames) live in $MAGI2_CACHE_HOST/serve while the service runs.
# Smoke test without the preview/refiner/text-encoder weights:
#   SKIP_LOAD_MODEL=1 MAGI2_FAKE_TEXT_ENCODER=1 scripts/serve_local_2gpu.sh --resolution 540p
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT="${MAGI2_CKPT_ROOT_HOST:-$(dirname "$REPO")/ckpt}"
CACHE="${MAGI2_CACHE_HOST:-$(dirname "$REPO")/cache}"
IMAGE="${MAGI2_IMAGE:-sandai/magi-2-preview:latest}"
NAME="${MAGI2_SERVE_NAME:-magi2-svc-serve}"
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
  1080p) CONFIG=configs/local/2gpu_refiner.json
         # Free preview experts while the refiner runs; re-stream per clip.
         : "${MAGI2_PREVIEW_RELEASE_EXPERTS:=1}" ;;
  *)     CONFIG=configs/local/2gpu_preview.json ;;
esac

# Pre-quantized NVFP4 preview checkpoint (scripts/quantize_nvfp4.py): used with
# MAGI2_MOE_QUANT=nvfp4 when complete; MAGI2_NVFP4_CKPT_HOST=none forces quantize-at-load.
# Same rule as scripts/run_local_2gpu.sh.
NVFP4_CKPT="${MAGI2_NVFP4_CKPT_HOST:-$(dirname "$REPO")/ckpt-nvfp4}"
NVFP4_MOUNT=()
if [[ "${MAGI2_MOE_QUANT:-}" == nvfp4 && "$NVFP4_CKPT" != none && -f "$NVFP4_CKPT/preview/nvfp4_manifest.json" ]]; then
  NVFP4_MOUNT=(-v "$NVFP4_CKPT":/ckpt-nvfp4:ro -e MAGI2_NVFP4_CKPT=/ckpt-nvfp4)
  echo "[serve_local_2gpu] NVFP4 checkpoint -> $NVFP4_CKPT" >&2
fi

mkdir -p "$CACHE/home" "$CACHE/magi_compiler" "$CACHE/magi_attention" "$CACHE/serve"
echo "[serve_local_2gpu] container $NAME, http://127.0.0.1:$PORT, mode $RESOLUTION" >&2

docker run --rm --name "$NAME" --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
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
  -e MAGI2_MOE_QUANT="${MAGI2_MOE_QUANT:-}" \
  -e MAGI2_NVFP4_BLOCK_SCALE="${MAGI2_NVFP4_BLOCK_SCALE:-}" "${NVFP4_MOUNT[@]}" \
  -e MAGI2_PREVIEW_OFFLOAD_MODE="${MAGI2_PREVIEW_OFFLOAD_MODE:-gpu}" \
  -e MAGI2_TEXT_ENC_OFFLOAD_MODE="${MAGI2_TEXT_ENC_OFFLOAD_MODE:-cpu}" \
  -e MAGI2_REFINER_OFFLOAD_MODE="${MAGI2_REFINER_OFFLOAD_MODE:-roundtrip}" \
  -e MAGI2_VAE_OFFLOAD_MODE="${MAGI2_VAE_OFFLOAD_MODE:-gpu}" \
  -e MAGI2_PREVIEW_RELEASE_EXPERTS="${MAGI2_PREVIEW_RELEASE_EXPERTS:-0}" \
  -e SKIP_LOAD_MODEL="${SKIP_LOAD_MODEL:-0}" \
  -e MAGI2_FAKE_TEXT_ENCODER="${MAGI2_FAKE_TEXT_ENCODER:-0}" \
  -e MAGI2_ATTN_BACKEND="${MAGI2_ATTN_BACKEND:-}" \
  -e MAGI2_REFINER_ATTN="${MAGI2_REFINER_ATTN:-}" \
  -e MAGI2_DUMP_ATTN_RANGES="${MAGI2_DUMP_ATTN_RANGES:-}" \
  -e MAGI2_VG="${MAGI2_VG:-}" -e MAGI2_AG="${MAGI2_AG:-}" \
  -e MAGI2_TURBO_VAE="${MAGI2_TURBO_VAE:-}" \
  -e MAGI2_SERVE_KEEP="${MAGI2_SERVE_KEEP:-20}" \
  -e MAGI2_SERVE_DESYNC_GRACE_S="${MAGI2_SERVE_DESYNC_GRACE_S:-120}" \
  -e MAGI2_SERVE_QUANT="${MAGI2_SERVE_QUANT:-}" \
  -e MAGI2_SERVE_EXIT_TRACE="${MAGI2_SERVE_EXIT_TRACE:-}" \
  -e MAGI2_SERVE_FAULT_INJECTION="${MAGI2_SERVE_FAULT_INJECTION:-}" \
  -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}" \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e NCCL_ALGO='^NVLS' \
  -e NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}" \
  "$IMAGE" \
  torchrun --nnodes=1 --nproc_per_node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:29500 \
    inference/pipeline/serve.py --config "$CONFIG" --resolution "$RESOLUTION" \
    --host 0.0.0.0 --port 8189 "${ARGS[@]}" &
DOCKER_PID=$!

STOPPING=0
stop_service() {
  [[ "$STOPPING" == 1 ]] && return
  STOPPING=1
  echo "[serve_local_2gpu] stopping $NAME (up to ${STOP_TIMEOUT}s)" >&2
  request_stop
}
trap stop_service INT TERM

RC=0
while kill -0 "$DOCKER_PID" 2>/dev/null; do
  wait "$DOCKER_PID" && RC=0 || RC=$?
done
if [[ "$STOPPING" == 1 ]]; then
  echo "[serve_local_2gpu] stopped on request (container exit status $RC)" >&2
  exit 0
fi
echo "[serve_local_2gpu] service exited with status $RC" >&2
exit "$RC"
