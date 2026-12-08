#!/usr/bin/env bash
# Erfasst Hardware-/Softwarestand des Jetson nach raw/env_<datum>.txt
set -euo pipefail
OUT="raw/env_$(date +%F_%H%M).txt"; mkdir -p raw
{
  echo "## date"; date -Is
  echo "## L4T"; cat /etc/nv_tegra_release 2>/dev/null || true
  echo "## model"; tr -d '\0' < /proc/device-tree/model 2>/dev/null; echo
  echo "## nvpmodel"; nvpmodel -q 2>/dev/null || true
  echo "## packages"; dpkg -l | grep -Ei 'nvidia-jetpack|tensorrt|cudnn|cuda-toolkit' | awk '{print $2, $3}' || true
  echo "## python"; python3 -c 'import sys;print(sys.version)'
  python3 -c 'import tensorrt as t;print("tensorrt",t.__version__)' 2>/dev/null || echo "tensorrt python: n/a"
  python3 -c 'import torch;print("torch",torch.__version__,"cuda",torch.cuda.is_available())' 2>/dev/null || echo "torch: n/a"
  python3 -c 'import ultralytics as u;print("ultralytics",u.__version__)' 2>/dev/null || echo "ultralytics: n/a"
  echo "## disk/mem"; df -h / | tail -1; free -h | head -2
} | tee "$OUT"
echo "-> $OUT"
