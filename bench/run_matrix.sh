#!/usr/bin/env bash
# Benchmark-Matrix auf dem Jetson: Power-Mode × Engine. Braucht sudo für nvpmodel/jetson_clocks.
# MODES anpassen: `nvpmodel -p --verbose` zeigt die IDs (Orin Nano: typ. 0=15W, 1=7W, ggf. MAXN SUPER).
set -euo pipefail
MODES=(${MODES:-1 0})
DATA="${DATA:?DATA=<dataset.yaml> setzen}"
ITER="${ITER:-500}"
mkdir -p raw
for m in "${MODES[@]}"; do
  nvpmodel -m "$m"; sleep 5; jetson_clocks || true
  for eng in models/engines/*.engine; do
    tag="m${m}_$(basename "$eng" .engine)"
    s=$(sed -E 's/.*_([0-9]+)$/\1/' <<<"$(basename "$eng" .engine)")
    tegrastats --interval 200 --logfile "raw/tegra_${tag}.log" & TP=$!
    /usr/src/tensorrt/bin/trtexec --loadEngine="$eng" --iterations="$ITER" --warmUp=2000 \
      --percentile=50,95,99 > "raw/trtexec_${tag}.log" 2>&1 || true
    kill $TP; wait $TP 2>/dev/null || true
    # Genauigkeit der Engine (mAP) auf dem Val-Split
    yolo val model="$eng" data="$DATA" imgsz="$s" device=0 batch=1 > "raw/val_${tag}.log" 2>&1 || true
    echo "done $tag"
  done
done
