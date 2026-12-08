"""Fasst raw/-Logs zu einer CSV zusammen: python bench/parse.py raw results/summary.csv"""
import csv
import re
import statistics
import sys
from pathlib import Path

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for log in sorted(raw.glob("trtexec_*.log")):
    tag = log.stem.removeprefix("trtexec_")
    t = log.read_text(errors="replace")
    thr = re.search(r"Throughput: ([\d.]+) qps", t)
    lat_line = next((ln for ln in t.splitlines() if "Latency: min" in ln), "")

    def pick(pattern):
        hit = re.search(pattern, lat_line)
        return hit.group(1) if hit else ""
    val = (raw / f"val_{tag}.log")
    m = re.search(r"\s+all\s+\d+\s+\d+\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)", val.read_text(errors="replace")) if val.exists() else None
    tg = raw / f"tegra_{tag}.log"
    watts, temps = [], []
    if tg.exists():
        for line in tg.read_text(errors="replace").splitlines():
            p = re.search(r"VDD_IN (\d+)mW", line)
            if p:
                watts.append(int(p.group(1)) / 1000)
            c = re.search(r"gpu@([\d.]+)C", line, re.I)
            if c:
                temps.append(float(c.group(1)))
    rows.append({
        "tag": tag,
        "fps": thr.group(1) if thr else "",
        "lat_mean_ms": pick(r"mean = ([\d.]+) ms"),
        "lat_p50_ms": pick(r"median = ([\d.]+) ms"),
        "lat_p95_ms": pick(r"percentile\(95%\) = ([\d.]+) ms"),
        "mAP50": m.group(1) if m else "",
        "mAP50_95": m.group(2) if m else "",
        "watt_mean": f"{statistics.mean(watts):.2f}" if watts else "",
        "gpu_temp_max": f"{max(temps):.1f}" if temps else "",
    })
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["tag"])
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} Zeilen -> {out}")
