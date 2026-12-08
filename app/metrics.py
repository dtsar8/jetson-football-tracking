from dataclasses import dataclass, field

from app.config import (
    ACTIVITY_DISTANCE_WEIGHT,
    ACTIVITY_POSSESSION_WEIGHT,
    DISTANCE_GAP_S,
    MIN_TOUCH_PX,
    POSSESSION_CONFIRM_FRAMES,
    POSSESSION_RESET_S,
    TOUCH_HEIGHT_FRACTION,
)
from app.possession import PossessionTracker
from app.teams import TeamBook


def zone_of(x: float, width: float) -> str:
    if width <= 0:
        return "центр"
    if x < width / 3:
        return "левая треть"
    if x < 2 * width / 3:
        return "центр"
    return "правая треть"


def foot_point(xyxy) -> tuple[float, float]:
    x1, y1, x2, y2 = xyxy
    return (float(x1) + float(x2)) / 2.0, float(y2)


def point_rect_distance(px: float, py: float, xyxy) -> float:
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    cx = min(max(px, x1), x2)
    cy = min(max(py, y1), y2)
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


def touch_radius(xyxy) -> float:
    height = max(1.0, float(xyxy[3]) - float(xyxy[1]))
    return max(MIN_TOUCH_PX, TOUCH_HEIGHT_FRACTION * height)


@dataclass
class Det:
    track_id: int
    xyxy: tuple
    label: str
    role: str
    jersey_bgr: tuple[float, float, float] | None = None


@dataclass
class TrackState:
    track_id: int
    label: str
    role: str
    team: str
    frames: int = 0
    first_t: float | None = None
    last_t: float | None = None
    last_foot: tuple[float, float] | None = None
    last_foot_t: float | None = None
    distance_px: float = 0.0
    max_speed_px_s: float = 0.0
    zone_counts: dict = field(
        default_factory=lambda: {"левая треть": 0, "центр": 0, "правая треть": 0}
    )
    possession_frames: int = 0
    passes_made: int = 0
    passes_received: int = 0
    touches: int = 0
    color: tuple[float, float, float] | None = None
    activity: int = 0

    @property
    def visible_s(self) -> float:
        if self.first_t is None or self.last_t is None:
            return 0.0
        return max(0.0, self.last_t - self.first_t)


def new_state(det: Det) -> TrackState:
    if det.label == "судья":
        team = "судья"
    elif det.label == "мяч":
        team = "мяч"
    else:
        team = "не определена"
    return TrackState(track_id=det.track_id, label=det.label, role=det.role, team=team)


class MatchAccumulator:
    def __init__(self) -> None:
        self.states: dict[int, TrackState] = {}
        self.teams = TeamBook()
        self.possession = PossessionTracker(
            confirm_frames=POSSESSION_CONFIRM_FRAMES,
            reset_gap_s=POSSESSION_RESET_S,
        )

    def update(self, items: list[Det], t: float, width: float) -> None:
        players: list[Det] = []
        ball: Det | None = None
        for det in items:
            if det.track_id is None:
                continue
            state = self.states.get(det.track_id)
            if state is None:
                state = new_state(det)
                self.states[det.track_id] = state
            self._move(state, det, t, width)
            if det.label == "игрок":
                players.append(det)
                self.teams.add(det.track_id, det.jersey_bgr)
            elif det.label == "мяч" and ball is None:
                ball = det

        nearest = None
        if ball is not None and players:
            bx = (float(ball.xyxy[0]) + float(ball.xyxy[2])) / 2.0
            by = (float(ball.xyxy[1]) + float(ball.xyxy[3])) / 2.0
            ranked = []
            for det in players:
                dist = point_rect_distance(bx, by, det.xyxy)
                if dist <= touch_radius(det.xyxy):
                    ranked.append((dist, det.track_id))
            if ranked:
                ranked.sort()
                nearest = ranked[0][1]
        if ball is not None:
            self.possession.step(t, nearest, self.states)
        self.teams.assign(self.states)

    def _move(self, state: TrackState, det: Det, t: float, width: float) -> None:
        fx, fy = foot_point(det.xyxy)
        state.frames += 1
        if state.first_t is None:
            state.first_t = t
        state.last_t = t
        state.zone_counts[zone_of(fx, width)] += 1
        if state.last_foot is not None and state.last_foot_t is not None:
            dt = t - state.last_foot_t
            if 0 < dt <= DISTANCE_GAP_S:
                dist = ((fx - state.last_foot[0]) ** 2 + (fy - state.last_foot[1]) ** 2) ** 0.5
                state.distance_px += dist
                state.max_speed_px_s = max(state.max_speed_px_s, dist / dt)
        state.last_foot = (fx, fy)
        state.last_foot_t = t


def _bgr_hex(color) -> str | None:
    if color is None:
        return None
    b, g, r = (int(max(0, min(255, v))) for v in color)
    return f"#{r:02x}{g:02x}{b:02x}"


def _speed(distance_px: float, visible_s: float) -> float:
    if visible_s <= 1e-6:
        return 0.0
    return distance_px / visible_s


def apply_activity(players: list[TrackState]) -> None:
    if not players:
        return
    max_dist = max(p.distance_px for p in players)
    max_poss = max(p.possession_frames for p in players)
    for player in players:
        dist_part = (player.distance_px / max_dist) if max_dist > 0 else 0.0
        poss_part = (player.possession_frames / max_poss) if max_poss > 0 else 0.0
        score = ACTIVITY_DISTANCE_WEIGHT * dist_part + ACTIVITY_POSSESSION_WEIGHT * poss_part
        player.activity = int(round(100 * score))


def _row(state: TrackState, frame_dt: float, meters_per_pixel: float | None) -> dict:
    visible = state.frames * frame_dt
    avg_px = _speed(state.distance_px, visible)
    row = {
        "track_id": state.track_id,
        "label": state.label,
        "role": state.role,
        "team": state.team,
        "color": _bgr_hex(state.color),
        "frames": state.frames,
        "time_s": round(visible, 2),
        "distance_px": round(state.distance_px, 1),
        "avg_speed_px_s": round(avg_px, 1),
        "max_speed_px_s": round(state.max_speed_px_s, 1),
        "zones": dict(state.zone_counts),
        "main_zone": max(state.zone_counts, key=state.zone_counts.get),
        "possession_s": round(state.possession_frames * frame_dt, 2),
        "passes_made": state.passes_made,
        "passes_received": state.passes_received,
        "touches": state.touches,
        "activity": state.activity,
    }
    if meters_per_pixel is not None and meters_per_pixel > 0:
        distance_m = state.distance_px * meters_per_pixel
        row["distance_m"] = round(distance_m, 2)
        row["distance_km"] = round(distance_m / 1000.0, 3)
        row["avg_speed_kmh"] = round(avg_px * meters_per_pixel * 3.6, 2)
        row["max_speed_kmh"] = round(state.max_speed_px_s * meters_per_pixel * 3.6, 2)
    return row


def build_report(
    acc: MatchAccumulator,
    *,
    video: dict,
    frame_dt: float,
    meters_per_pixel: float | None,
    detector_name: str,
    limitations: list[str],
    frame_width_m: float | None = None,
) -> dict:
    acc.teams.assign(acc.states)
    players = [s for s in acc.states.values() if s.label == "игрок"]
    others = [s for s in acc.states.values() if s.label != "игрок"]
    apply_activity(players)
    players.sort(key=lambda s: (-s.activity, -s.distance_px, s.track_id))
    others.sort(key=lambda s: (s.label, s.track_id))
    return {
        "detector": detector_name,
        "video": video,
        "calibration": {
            "meters_per_pixel": meters_per_pixel,
            "frame_width_m": frame_width_m,
            "unit": "км" if meters_per_pixel else "пиксели кадра",
        },
        "players": [_row(s, frame_dt, meters_per_pixel) for s in players],
        "others": [_row(s, frame_dt, meters_per_pixel) for s in others],
        "passes": list(acc.possession.passes),
        "limitations": limitations,
    }
