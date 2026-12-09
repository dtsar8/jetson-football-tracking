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

# Скорость игрока меряем окнами по 1 с: межкадровая скорость шумит от дрожания рамки.
SPEED_WINDOW_S = 1.0
# Удар: мяч ушёл от игрока и в течение SHOT_WINDOW_S влетел в зону ворот, никем не принятый.
# Зоны ворот – для неподвижной камеры на всё поле: ворота у левого/правого края кадра.
SHOT_WINDOW_S = 1.5
GOAL_ZONE_X = 0.07          # доля ширины кадра от края
GOAL_ZONE_Y = (0.30, 0.70)  # доля высоты кадра
SHOT_MIN_SPEED_W = 0.25     # минимальная скорость мяча, ширин кадра в секунду
# Быстрее этого человек не бегает (рекорды ≈ 36–38 км/ч). Отрезок быстрее – перескок трека
# или ошибка масштаба: в пробег и скорость не идёт.
MAX_PLAUSIBLE_KMH = 40.0
