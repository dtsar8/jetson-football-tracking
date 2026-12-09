"""Genauigkeit (mAP) PyTorch vs TensorRT FP32/FP16/INT8 auf demselben Val-Split.

python3 -m bench.accuracy --data coco.yaml models/yolo11n.pt models/engines/yolo11n_*_640.engine \
    --out raw/accuracy_coco.json
Das erste Modell ist die Referenz (PyTorch); für alle anderen werden Deltas in Prozentpunkten berechnet.
Gleiche imgsz/batch/conf/iou für alle Modelle, sonst ist der Vergleich wertlos.
"""
import argparse
import json
import re
import time
from pathlib import Path

PREC_RE = re.compile(r"_(fp32|fp16|int8)_(\d+)$")


def tag_of(weights: str) -> str:
    stem = Path(weights).stem
    m = PREC_RE.search(stem)
    return f"trt_{m.group(1)}" if m and weights.endswith(".engine") else "pytorch"


def imgsz_of(weights: str, default: int) -> int:
    m = PREC_RE.search(Path(weights).stem)
    return int(m.group(2)) if m else default


def with_deltas(rows: list[dict]) -> list[dict]:
    """Ergänzt Deltas (Prozentpunkte) gegenüber der ersten Zeile, auch pro Klasse."""
    if not rows:
        return rows
    ref = rows[0]
    for r in rows:
        r["d_map50_pp"] = round(100 * (r["map50"] - ref["map50"]), 2)
        r["d_map50_95_pp"] = round(100 * (r["map50_95"] - ref["map50_95"]), 2)
        r["d_per_class_pp"] = {
            k: round(100 * (v - ref["per_class_map50_95"][k]), 2)
            for k, v in r["per_class_map50_95"].items() if k in ref["per_class_map50_95"]
        }
    return rows


def evaluate(weights: str, data: str, imgsz: int, classes: list[str] | None) -> dict:
    from ultralytics import YOLO

    model = YOLO(weights, task="detect")
    t0 = time.perf_counter()
    m = model.val(data=data, imgsz=imgsz, batch=1, device=0, conf=0.001, iou=0.7,
                  plots=False, verbose=False)
    names = m.names
    per_class = {names[c]: float(m.box.maps[c]) for c in m.box.ap_class_index}
    if classes:
        per_class = {k: v for k, v in per_class.items() if k in classes}
    return {
        "weights": weights,
        "tag": tag_of(weights),
        "imgsz": imgsz,
        "map50": float(m.box.map50),
        "map50_95": float(m.box.map),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "per_class_map50_95": per_class,
        "inference_ms": round(m.speed["inference"], 2),
        "val_s": round(time.perf_counter() - t0, 1),
    }


def table(rows: list[dict]) -> str:
    lines = ["| Modell | mAP50 | mAP50-95 | Δ mAP50-95 (pp) | P | R |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['tag']} | {r['map50']:.4f} | {r['map50_95']:.4f} | {r['d_map50_95_pp']:+.2f} "
                     f"| {r['precision']:.3f} | {r['recall']:.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="+", help="erstes = Referenz (PyTorch .pt)")
    ap.add_argument("--data", required=True, help="dataset.yaml mit val-Split (coco.yaml oder datasets/football/data.yaml)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--classes", nargs="*", help="nur diese Klassen pro Klasse ausgeben, z.B. person 'sports ball'")
    ap.add_argument("--out", default="raw/accuracy.json")
    a = ap.parse_args()

    rows = with_deltas([evaluate(w, a.data, imgsz_of(w, a.imgsz), a.classes) for w in a.weights])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"data": a.data, "rows": rows}, indent=2, ensure_ascii=False))
    print(table(rows))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
