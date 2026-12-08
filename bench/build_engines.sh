#!/usr/bin/env bash
# Baut TensorRT-Engines AUF DEM JETSON (Engines sind gerätespezifisch), im Container ausführen.
# Nutzung: bash bench/build_engines.sh [gewichte.pt] [dataset.yaml|-] [imgsz...]
#   Standard: models/yolo11n.pt, ohne INT8, imgsz 640.
#   INT8 nur mit echten Kalibrierdaten (dataset.yaml), nicht mit trtexec-Zufallsskalen.
#   Beispiel: bash bench/build_engines.sh models/football.pt datasets/football/data.yaml 640 960
# Ausgabe: models/engines/<name>_<prec>_<imgsz>.engine (gemountetes Volume) + raw/engine_hashes.txt
set -euo pipefail
PT="${1:-models/yolo11n.pt}"
DATA="${2:--}"
if (( $# > 2 )); then shift 2; SIZES=("$@"); else SIZES=(640); fi
PRECS=(fp32 fp16); [[ "$DATA" != "-" ]] && PRECS+=(int8)

# SONAME-Links für gemountete Host-TensorRT-Libs (ldconfig legt libnvinfer.so.10 usw. an)
ldconfig 2>/dev/null || true
python3 -c "import tensorrt as t; print('TensorRT', t.__version__)" || { echo "TensorRT im Container fehlt (compose.jetson.yaml Mounts?)" >&2; exit 1; }
[[ -f "$PT" ]] || { echo "Gewichte fehlen: $PT" >&2; exit 1; }
name="$(basename "${PT%.pt}")"
mkdir -p models/engines raw
for s in "${SIZES[@]}"; do
  for prec in "${PRECS[@]}"; do
    flags=()
    [[ $prec == fp16 ]] && flags=(half=True)
    [[ $prec == int8 ]] && flags=(int8=True "data=$DATA")
    log="raw/build_${name}_${prec}_${s}.log"
    echo "== $name $prec $s"
    t0=$(date +%s)
    yolo export model="$PT" format=engine imgsz="$s" device=0 workspace=2 "${flags[@]}" 2>&1 | tee "$log"
    dst="models/engines/${name}_${prec}_${s}.engine"
    mv "${PT%.pt}.engine" "$dst"
    echo "build_s=$(( $(date +%s) - t0 ))" | tee -a "$log"
    sha256sum "$dst" >> raw/engine_hashes.txt
  done
done
ls -la models/engines
