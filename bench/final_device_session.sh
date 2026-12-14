#!/usr/bin/env bash
# Letzte Geräte-Session (RUNBOOK Abschnitt 5), NUR der MAXN-Teil.
# Auf dem Jetson ausführen: sudo bash bench/final_device_session.sh
# Was es tut: env_capture, MAXN-Modus aus /etc/nvpmodel.conf finden, umschalten,
# Hybrid-FP16-E2E (encoder pipe) mit tegrastats laufen lassen, danach garantiert
# auf den vorherigen Modus (15 W) zurückschalten (trap auf EXIT).
# Voraussetzung: Container fb-fb-1 läuft, yolo11n_fp16_640.engine existiert (RUNBOOK 3c).
set -euo pipefail
cd "$(dirname "$0")/.."
LOG="raw/tegra_football_fp16_hybrid_maxn.log"
OUT="raw/e2e_football_fp16_hybrid_maxn.json"
mkdir -p raw

BEFORE_ID="$(nvpmodel -q 2>/dev/null | tail -n 1 | tr -d '[:space:]')"
[[ "$BEFORE_ID" =~ ^[0-9]+$ ]] || { echo "Kann aktuelle nvpmodel-ID nicht lesen (nvpmodel -q):" >&2; nvpmodel -q >&2; exit 1; }

PMODE_LINE="$(grep 'POWER_MODEL' /etc/nvpmodel.conf | grep -i 'MAXN' | head -n 1 || true)"
MAXN_ID="$(printf '%s' "$PMODE_LINE" | sed -nE 's/.*ID=([0-9]+).*/\1/p')"
[[ -n "$MAXN_ID" ]] || {
  echo "MAXN-Modus in /etc/nvpmodel.conf nicht gefunden. Verfügbar:" >&2
  grep 'POWER_MODEL ID=' /etc/nvpmodel.conf >&2 || true
  exit 1
}
echo "Aktuell: Modus $BEFORE_ID | MAXN-ID: $MAXN_ID"

revert() {
  kill "${TEGRA_PID:-}" 2>/dev/null || true
  sudo nvpmodel -m "$BEFORE_ID" || true
  echo "Zurückgeschaltet auf Modus $BEFORE_ID:"
  nvpmodel -q || true
}
trap revert EXIT

bash bench/env_capture.sh
docker ps --format '{{.Names}}' | grep -qx 'fb-fb-1' || {
  echo "Container fb-fb-1 läuft nicht. Erst: docker compose -f compose.jetson.yaml up -d fb" >&2
  exit 1
}

sudo nvpmodel -m "$MAXN_ID"
sudo jetson_clocks || true
nvpmodel -q

tegrastats --interval 500 --logfile "$LOG" &
TEGRA_PID=$!

docker compose -f compose.jetson.yaml exec fb python3 -m bench.e2e data/clip.mp4 --encoder pipe \
  --weights models/engines/football_fp16_640.engine --out "$OUT"

kill "$TEGRA_PID" 2>/dev/null || true
TEGRA_PID=""
trap - EXIT
revert

echo "Ergebnis: $OUT"
echo "Mittlere Leistungsaufnahme (VDD_IN) aus $LOG:"
grep -oE 'VDD_IN [0-9]+mW' "$LOG" | awk '{s+=$2; n++} END {if (n) printf "mean_W=%.2f (n=%d)\n", s/n/1000, n; else print "keine Werte"}'
echo "fps/Watt am PC aus $OUT (fps_e2e) und mean_W rechnen; raw/ danach auf den PC übernehmen (T8)."
