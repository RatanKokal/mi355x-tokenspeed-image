#!/usr/bin/env bash
# Unprofiled InferenceX-style sweep (gpt-oss-120b, 8k/1k, conc 1..256) for each arm in $ARMS; resumable; uploads after each arm.
set -uo pipefail
source "$(dirname "$0")/env.sh"
L=/workspace/logs; mkdir -p "$L" "$RESULTS_DIR"
stamp() { echo "[$(date +%T)] $*"; }
stop_server() { pkill -f "[t]okenspeed serve"; pkill -f "[t]okenspeed"; sleep 10; }
for P in $ARMS; do
  T=${P}_8k1k; stamp "=== bench $P"
  all=1; for c in ${CONCURRENCIES:-1 4 8 16 32 64 128 256}; do [ -f "$RESULTS_DIR/$T/c${c}.json" ] || all=0; done
  if [ "$all" = 1 ] && [ "${SKIP_DONE:-1}" = 1 ]; then stamp "already done"; continue; fi
  PROFILE=$P setsid nohup /opt/scripts/serve.sh > $L/serve_${T}.log 2>&1 < /dev/null &
  for i in $(seq 1 120); do curl -sf localhost:$PORT/v1/models >/dev/null && break; sleep 10; done
  if curl -sf localhost:$PORT/v1/models >/dev/null; then PROFILE=$P /opt/scripts/bench.sh > $L/bench_${T}.log 2>&1
  else stamp "server $P failed to start (see $L/serve_${T}.log)"; fi
  stop_server
  /opt/scripts/s3_push.sh "$RESULTS_DIR/$T" "bench/$T" || stamp "upload not verified; results kept in $RESULTS_DIR/$T"
done
python3 /opt/scripts/summarize_bench.py "$RESULTS_DIR"/*_8k1k
mkdir -p "$RESULTS_DIR/logs" && cp -r "$L"/. "$RESULTS_DIR/logs/" 2>/dev/null
/opt/scripts/s3_push.sh "$RESULTS_DIR/logs" logs || true
stamp "ALL DONE"
