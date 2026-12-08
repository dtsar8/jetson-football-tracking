from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "jobs"
MODELS_DIR = ROOT / "models"
MAX_UPLOAD_BYTES = 400 * 1024 * 1024
ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# Разрыв длиннее этого не складываем в дистанцию: игрок пропал и вынырнул в другом месте.
DISTANCE_GAP_S = 0.75
POSSESSION_RESET_S = 1.5
POSSESSION_CONFIRM_FRAMES = 2
# Касание, если мяч не дальше этой доли высоты рамки игрока.
TOUCH_HEIGHT_FRACTION = 0.45
MIN_TOUCH_PX = 18.0
ACTIVITY_DISTANCE_WEIGHT = 0.7
ACTIVITY_POSSESSION_WEIGHT = 0.3
