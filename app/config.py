from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "jobs"
MODELS_DIR = ROOT / "models"
MAX_UPLOAD_BYTES = 400 * 1024 * 1024
ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# Don't accumulate gaps longer than this in distance: the player vanished and reappeared elsewhere.
DISTANCE_GAP_S = 0.75
POSSESSION_RESET_S = 1.5
POSSESSION_CONFIRM_FRAMES = 2
# Touch, if the ball is no farther than this fraction of the player's frame height.
TOUCH_HEIGHT_FRACTION = 0.45
MIN_TOUCH_PX = 18.0
ACTIVITY_DISTANCE_WEIGHT = 0.7
ACTIVITY_POSSESSION_WEIGHT = 0.3

# We measure player speed in 1-second windows: inter-frame speed is noisy from frame shaking.
SPEED_WINDOW_S = 1.0
# Shot: the ball went off the player and within SHOT_WINDOW_S entered the goal zone, uncaught by anyone.
# Goal zones: for a fixed camera on the entire field: goals at the left/right edge of the frame.
SHOT_WINDOW_S = 1.5
GOAL_ZONE_X = 0.07          # fraction of frame width from edge
GOAL_ZONE_Y = (0.30, 0.70)  # fraction of frame height
SHOT_MIN_SPEED_W = 0.25     # minimum ball speed, in frame width per second
# No one runs faster than this (records ≈ 36–38 km/h). Faster segment - track skip or error.
# Or scale error: neither running nor speed applies.
MAX_PLAUSIBLE_KMH = 40.0
