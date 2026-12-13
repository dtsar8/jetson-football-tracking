# Datensatz (T2)

## Quelle
- Name: football-players-detection (Roboflow Universe)
- Workspace/Projekt: roboflow-jvuqo / football-players-detection-3zvbc
- Version: 20
- URL: https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/20
- Export-Format: YOLOv11, Export-Datum 2025-08-02
- Download: 2026-12-12

## Lizenz
CC BY 4.0 – https://creativecommons.org/licenses/by/4.0/
Namensnennung: Datensatz „football-players-detection“ von roboflow-jvuqo, Roboflow Universe.

## Klassen
`0 ball`, `1 goalkeeper`, `2 player`, `3 referee` (Reihenfolge wie in `data.yaml`, passt zu `app/classify.py`)

## Umfang und Klassenverteilung (Annotationen, gezählt 2026-12-14)
| Split | Bilder | ball | goalkeeper | player | referee |
|---|---:|---:|---:|---:|---:|
| train | 298 | 258 | 230 | 5955 | 690 |
| valid | 49 | 45 | 39 | 973 | 117 |
| test | 25 | 24 | 19 | 499 | 56 |
| gesamt | 372 | 327 | 288 | 7427 | 863 |

47 Bilder enthalten keinen Ball (train 41, valid 4, test 2).

## Vorverarbeitung (durch Roboflow-Export, siehe `README.roboflow.txt` im Archiv)
- Auto-Orientation (EXIF-Orientierung entfernt)
- Resize auf 576×576 (**Stretch**, kein Letterbox – Seitenverhältnis wird verzerrt)
- Keine Augmentation

## Auswahl
Gewählt wegen: Ball annotiert, Broadcast-Perspektive wie die Ziel-Clips, 372 Bilder gesamt (≥ 300), CC BY 4.0.

## Einschränkungen
- Klein (372 Bilder) und stark imbalanced: 7427 player- gegenüber nur 327 ball-Annotationen – Ball-mAP im Fine-Tuning (T3) gesondert ausweisen, nicht nur gesamt-mAP.
- 576×576-Stretch im Datensatz vs. Letterbox zur Laufzeit (imgsz 640) – mögliche Domänenlücke, bei der Auswertung (T3/T5) beachten.
- Eine Quelle, eine Perspektive (Broadcast) – Generalisierung auf andere Kameras/Clips offen.

## Ablage
`datasets/football/` (nicht im Git, per `.gitignore`: `datasets/*` ausser dieser README), Konfiguration: `datasets/football/data.yaml`. Archiv `football-players-detection.v20-rf-detr-m.yolov11.zip` liegt unverändert daneben.

## Verwendung (T3)
    python3 bench/train.py --data datasets/football/data.yaml --model models/yolo11n.pt --epochs 60 --name fb_n

Voraussetzung: PC/Colab mit GPU und Ultralytics (siehe `RUNBOOK_JETSON.md`, Schritt 4). Ergebnis: `runs/train/fb_n/weights/best.pt` → `models/football.pt`.

## Prüfung (2026-12-14)
- Archiv-Integrität: `unzip -t` ohne Fehler.
- Entpackt: Bilder = Label-Dateien je Split (298/49/25), alle Labels 5 Felder, Klassen-IDs 0–3, Koordinaten in [0, 1], keine leeren Label-Dateien.
- Alle Bilder 576×576 JPEG.
- Namensnennung CC BY 4.0 (oben) muss beim Veröffentlichen des Repos (T7) im Haupt-README bleiben.
