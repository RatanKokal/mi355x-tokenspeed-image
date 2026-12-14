#!/usr/bin/env bash
# Serve gpt-oss-120b (MXFP4) on one MI355X, TP=1, with TokenSpeed.
#   PROFILE=tokenspeed      defaults (upstream auto-selected attention/MoE backends)
#   PROFILE=tokenspeed_fp8kv  same + --kv-cache-dtype fp8 (upstream's gpt-oss recipe uses an fp8 KV cache)
# Mirrors the ATOM arms: prefix caching off, GPU mem util 0.9. Extra args pass straight to `tokenspeed serve`.
# Env: MAX_MODEL_LEN (32768), MAX_NUM_SEQS (256), CHUNKED_PREFILL (8192), GPU_MEM_UTIL (0.9), KV_DTYPE.
set -euo pipefail
source "$(dirname "$0")/env.sh"
PROFILE="${PROFILE:-tokenspeed}"
MODEL_PATH="$MODEL_DIR"; [ -f "$MODEL_DIR/config.json" ] || MODEL_PATH="$MODEL_ID"
case "$PROFILE" in
  tokenspeed) ;;
  tokenspeed_fp8kv) KV_DTYPE=fp8;;
  *) echo "Unknown PROFILE=$PROFILE (tokenspeed|tokenspeed_fp8kv)" >&2; exit 1;;
esac
ARGS=(--served-model-name "$SERVED_NAME" --tensor-parallel-size 1 --host 0.0.0.0 --port "$PORT"
      --max-model-len "${MAX_MODEL_LEN:-32768}" --max-num-seqs "${MAX_NUM_SEQS:-256}"
      --chunked-prefill-size "${CHUNKED_PREFILL:-8192}" --gpu-memory-utilization "${GPU_MEM_UTIL:-0.9}"
      --disable-prefix-caching --disable-kvstore)
[ -n "${KV_DTYPE:-}" ] && ARGS+=(--kv-cache-dtype "$KV_DTYPE")
echo "PROFILE=$PROFILE model=$MODEL_PATH"
exec tokenspeed serve "$MODEL_PATH" "${ARGS[@]}" "$@"
